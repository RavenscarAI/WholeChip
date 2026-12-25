// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

#import "BridgeObjC.h"
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>

static NSString * const kDescCls = @"_ANEInMemoryModelDescriptor";
static NSString * const kModelCls = @"_ANEInMemoryModel";
static NSString * const kReqCls = @"_ANERequest";
static NSString * const kSurfCls = @"_ANEIOSurfaceObject";

struct RNBModelHandle {
    CFTypeRef modelRef, tempDirRef, reqClassRef, surfClassRef;
};

static NSString *rnb_err(NSError *err, NSString *fallback) {
    if (!err) return fallback;
    return [NSString stringWithFormat:@"%@ (code=%ld): %@", err.domain ?: @"unknown", (long)err.code, err.localizedDescription ?: fallback];
}

static RNBStatus rnb_load(const char *path, Class *d, Class *m, Class *r, Class *s, NSString **missing, NSString **detail) {
    if (!path || !path[0]) { if (detail) *detail = @"Empty framework path"; return RNBStatusFrameworkLoadFailed; }
    if (!dlopen(path, RTLD_NOW | RTLD_GLOBAL)) {
        const char *e = dlerror();
        if (detail) *detail = e ? [NSString stringWithUTF8String:e] : @"dlopen returned NULL";
        return RNBStatusFrameworkLoadFailed;
    }
    NSArray<NSString *> *names = @[kDescCls, kModelCls, kReqCls, kSurfCls];
    Class cls[4];
    for (NSUInteger i = 0; i < 4; i++) {
        if (!(cls[i] = NSClassFromString(names[i]))) {
            if (missing) *missing = names[i];
            if (detail) *detail = [NSString stringWithFormat:@"Missing class %@", names[i]];
            return RNBStatusClassMissing;
        }
    }
    if (d) *d = cls[0]; if (m) *m = cls[1]; if (r) *r = cls[2]; if (s) *s = cls[3];
    return RNBStatusOK;
}

static BOOL rnb_sel(Class cls, BOOL isClass, NSString *sel, NSString *owner, NSString **missing, NSString **detail) {
    SEL s = NSSelectorFromString(sel);
    if (isClass ? [cls respondsToSelector:s] : [cls instancesRespondToSelector:s]) return YES;
    NSString *msg = [NSString stringWithFormat:@"%@.%@", owner, sel];
    if (missing) *missing = msg;
    if (detail) *detail = [NSString stringWithFormat:@"Missing selector %@", msg];
    return NO;
}

RNBStatus rnb_probe_framework(const char *frameworkPath, NSString **missingItem, NSString **errorDetail) {
    Class d, m, r, s;
    RNBStatus st = rnb_load(frameworkPath, &d, &m, &r, &s, missingItem, errorDetail);
    if (st != RNBStatusOK) return st;
    NSArray *checks = @[
        @[d, @YES, @"modelWithMILText:weights:optionsPlist:", kDescCls],
        @[m, @YES, @"inMemoryModelWithDescriptor:", kModelCls],
        @[m, @NO, @"hexStringIdentifier", kModelCls],
        @[m, @NO, @"compileWithQoS:options:error:", kModelCls],
        @[m, @NO, @"loadWithQoS:options:error:", kModelCls],
        @[m, @NO, @"evaluateWithQoS:options:request:error:", kModelCls],
        @[m, @NO, @"unloadWithQoS:error:", kModelCls],
        @[s, @YES, @"objectWithIOSurface:", kSurfCls],
        @[r, @YES, @"requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:", kReqCls],
    ];
    for (NSArray *c in checks) {
        if (!rnb_sel(c[0], [c[1] boolValue], c[2], c[3], missingItem, errorDetail)) return RNBStatusSelectorMissing;
    }
    return RNBStatusOK;
}

RNBModelHandle *rnb_model_compile(
    const char *frameworkPath, NSData *milData, NSDictionary<NSString *, NSData *> *weights,
    unsigned int qos, RNBStatus *outStatus, NSString **outError
) {
    Class d, m, r, s;
    NSString *missing = nil, *detail = nil;
    RNBStatus st = rnb_load(frameworkPath, &d, &m, &r, &s, &missing, &detail);
    if (st != RNBStatusOK) { if (outStatus) *outStatus = st; if (outError) *outError = detail; return NULL; }
    NSMutableDictionary *wd = [NSMutableDictionary dictionary];
    for (NSString *rel in weights) wd[[@"@model_path/" stringByAppendingString:rel]] = @{@"offset": @0, @"data": weights[rel]};
    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(d, @selector(modelWithMILText:weights:optionsPlist:), milData, wd, nil);
    if (!desc) { if (outStatus) *outStatus = RNBStatusDescriptorFailed; if (outError) *outError = @"Descriptor creation returned nil"; return NULL; }
    id model = ((id(*)(Class, SEL, id))objc_msgSend)(m, @selector(inMemoryModelWithDescriptor:), desc);
    if (!model) { if (outStatus) *outStatus = RNBStatusModelCreateFailed; if (outError) *outError = @"In-memory model creation returned nil"; return NULL; }
    NSString *hex = ((NSString *(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
    NSString *tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *fsErr = nil;
    if (![fm createDirectoryAtPath:[tmp stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:&fsErr] ||
        ![milData writeToFile:[tmp stringByAppendingPathComponent:@"model.mil"] options:NSDataWritingAtomic error:&fsErr]) {
        if (outStatus) *outStatus = RNBStatusTempDirFailed;
        if (outError) *outError = rnb_err(fsErr, @"Failed preparing model temp directory");
        return NULL;
    }
    for (NSString *rel in weights) {
        NSString *dest = [tmp stringByAppendingPathComponent:rel];
        [fm createDirectoryAtPath:[dest stringByDeletingLastPathComponent] withIntermediateDirectories:YES attributes:nil error:nil];
        if (![weights[rel] writeToFile:dest options:NSDataWritingAtomic error:&fsErr]) {
            [fm removeItemAtPath:tmp error:nil];
            if (outStatus) *outStatus = RNBStatusTempDirFailed;
            if (outError) *outError = rnb_err(fsErr, @"Failed writing weight blob");
            return NULL;
        }
    }
    NSError *compErr = nil;
    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(model, @selector(compileWithQoS:options:error:), qos, @{}, &compErr)) {
        [fm removeItemAtPath:tmp error:nil];
        if (outStatus) *outStatus = RNBStatusCompileFailed;
        if (outError) *outError = rnb_err(compErr, @"compileWithQoS returned NO");
        return NULL;
    }
    RNBModelHandle *h = (RNBModelHandle *)calloc(1, sizeof(RNBModelHandle));
    h->modelRef = CFBridgingRetain(model); h->tempDirRef = CFBridgingRetain(tmp);
    h->reqClassRef = CFBridgingRetain(r); h->surfClassRef = CFBridgingRetain(s);
    if (outStatus) *outStatus = RNBStatusOK;
    return h;
}

NSString *rnb_model_temp_dir(RNBModelHandle *h) { return h ? (__bridge NSString *)h->tempDirRef : nil; }

RNBStatus rnb_model_load(RNBModelHandle *h, unsigned int qos, NSString **outError) {
    if (!h || !h->modelRef) return RNBStatusInvalidState;
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)((__bridge id)h->modelRef, @selector(loadWithQoS:options:error:), qos, @{}, &err);
    if (!ok && outError) *outError = rnb_err(err, @"loadWithQoS returned NO");
    return ok ? RNBStatusOK : RNBStatusLoadFailed;
}

static NSMutableArray *rnb_wrap_surfaces(Class surfCls, NSArray<NSValue *> *surfs, NSMutableArray *indices, NSString **outError) {
    NSMutableArray *out = [NSMutableArray arrayWithCapacity:surfs.count];
    for (NSUInteger i = 0; i < surfs.count; i++) {
        id obj = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(surfCls, @selector(objectWithIOSurface:), (IOSurfaceRef)surfs[i].pointerValue);
        if (!obj) { if (outError) *outError = @"objectWithIOSurface returned nil"; return nil; }
        [out addObject:obj]; [indices addObject:@(i)];
    }
    return out;
}

RNBStatus rnb_model_evaluate(RNBModelHandle *h, NSArray<NSValue *> *inS, NSArray<NSValue *> *outS, unsigned int qos, NSString **outError) {
    if (!h || !h->modelRef) return RNBStatusInvalidState;
    Class surfCls = (__bridge Class)h->surfClassRef, reqCls = (__bridge Class)h->reqClassRef;
    NSMutableArray *inIdx = [NSMutableArray array], *outIdx = [NSMutableArray array];
    NSMutableArray *ins = rnb_wrap_surfaces(surfCls, inS, inIdx, outError);
    NSMutableArray *outs = ins ? rnb_wrap_surfaces(surfCls, outS, outIdx, outError) : nil;
    if (!ins || !outs) return RNBStatusRequestFailed;
    id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
        reqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        ins, inIdx, outs, outIdx, nil, nil, @0);
    if (!req) { if (outError) *outError = @"Request creation returned nil"; return RNBStatusRequestFailed; }
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)((__bridge id)h->modelRef, @selector(evaluateWithQoS:options:request:error:), qos, @{}, req, &err);
    if (!ok && outError) *outError = rnb_err(err, @"evaluateWithQoS returned NO");
    return ok ? RNBStatusOK : RNBStatusEvaluateFailed;
}

RNBStatus rnb_model_unload(RNBModelHandle *h, unsigned int qos, NSString **outError) {
    if (!h || !h->modelRef) return RNBStatusInvalidState;
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)((__bridge id)h->modelRef, @selector(unloadWithQoS:error:), qos, &err);
    if (!ok && outError) *outError = rnb_err(err, @"unloadWithQoS returned NO");
    return ok ? RNBStatusOK : RNBStatusUnloadFailed;
}

void rnb_model_destroy(RNBModelHandle *h, BOOL removeTempDir) {
    if (!h) return;
    if (removeTempDir && h->tempDirRef) [[NSFileManager defaultManager] removeItemAtPath:(__bridge NSString *)h->tempDirRef error:nil];
    if (h->modelRef) CFRelease(h->modelRef);
    if (h->tempDirRef) CFRelease(h->tempDirRef);
    if (h->reqClassRef) CFRelease(h->reqClassRef);
    if (h->surfClassRef) CFRelease(h->surfClassRef);
    free(h);
}
