// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

#import "BridgeObjC.h"
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <os/lock.h>
#import <string.h>

static NSString * const kDescCls = @"_ANEInMemoryModelDescriptor";
static NSString * const kModelCls = @"_ANEInMemoryModel";
static NSString * const kReqCls = @"_ANERequest";
static NSString * const kSurfCls = @"_ANEIOSurfaceObject";

#define RNB_MAX_IO_SURFACES 16
#define RNB_REQUEST_CACHE_CAP 64

typedef struct RNBRequestCacheEntry {
    NSUInteger inCount;
    NSUInteger outCount;
    IOSurfaceRef inSurfs[RNB_MAX_IO_SURFACES];
    IOSurfaceRef outSurfs[RNB_MAX_IO_SURFACES];
    CFTypeRef reqRef; // retained _ANERequest
    BOOL mapped;
} RNBRequestCacheEntry;

struct RNBModelHandle {
    CFTypeRef modelRef;
    CFTypeRef tempDirRef;
    CFTypeRef reqClassRef;
    CFTypeRef surfClassRef;
    CFTypeRef clientRef;      // cached _ANEClient (from [model sharedConnection])
    CFTypeRef innerModelRef;  // cached _ANEModel  (from [model model])
    CFTypeRef emptyOptsRef;   // cached @{}
    BOOL canDirectEval;
    BOOL canMapIOSurfaces;
    os_unfair_lock cacheLock;
    NSUInteger cacheCount;
    RNBRequestCacheEntry cache[RNB_REQUEST_CACHE_CAP];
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

RNBStatus rnb_query_device_info(const char *frameworkPath, RNBDeviceInfo *outInfo) {
    if (!outInfo) return RNBStatusInvalidState;
    memset(outInfo, 0, sizeof(*outInfo));
    if (!frameworkPath || !frameworkPath[0]) return RNBStatusFrameworkLoadFailed;
    if (!dlopen(frameworkPath, RTLD_NOW | RTLD_GLOBAL)) return RNBStatusFrameworkLoadFailed;
    Class di = NSClassFromString(@"_ANEDeviceInfo");
    if (!di) return RNBStatusClassMissing;

    if ([di respondsToSelector:@selector(hasANE)]) {
        outInfo->hasANE = ((BOOL(*)(Class, SEL))objc_msgSend)(di, @selector(hasANE));
    }
    if ([di respondsToSelector:@selector(numANEs)]) {
        outInfo->numANEs = (int32_t)((long long(*)(Class, SEL))objc_msgSend)(di, @selector(numANEs));
    }
    if ([di respondsToSelector:@selector(numANECores)]) {
        outInfo->numANECores = (int32_t)((long long(*)(Class, SEL))objc_msgSend)(di, @selector(numANECores));
    }
    if ([di respondsToSelector:@selector(aneBoardType)]) {
        outInfo->boardType = (int64_t)((long long(*)(Class, SEL))objc_msgSend)(di, @selector(aneBoardType));
    }
    if ([di respondsToSelector:@selector(aneArchitectureType)]) {
        id v = ((id(*)(Class, SEL))objc_msgSend)(di, @selector(aneArchitectureType));
        const char *cs = [v isKindOfClass:[NSString class]] ? [(NSString *)v UTF8String] : NULL;
        if (cs) strlcpy(outInfo->architecture, cs, sizeof(outInfo->architecture));
    }
    if ([di respondsToSelector:@selector(aneSubType)]) {
        id v = ((id(*)(Class, SEL))objc_msgSend)(di, @selector(aneSubType));
        const char *cs = [v isKindOfClass:[NSString class]] ? [(NSString *)v UTF8String] : NULL;
        if (cs) strlcpy(outInfo->subType, cs, sizeof(outInfo->subType));
    }
    return RNBStatusOK;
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

static void rnb_clear_request_cache_locked(RNBModelHandle *h, BOOL unmap) {
    id model = h->modelRef ? (__bridge id)h->modelRef : nil;
    BOOL canUnmap = unmap && model && [model respondsToSelector:@selector(unmapIOSurfacesWithRequest:)];
    for (NSUInteger i = 0; i < h->cacheCount; i++) {
        RNBRequestCacheEntry *e = &h->cache[i];
        if (e->reqRef) {
            if (canUnmap && e->mapped) {
                ((void(*)(id, SEL, id))objc_msgSend)(model, @selector(unmapIOSurfacesWithRequest:), (__bridge id)e->reqRef);
            }
            CFRelease(e->reqRef);
            e->reqRef = NULL;
        }
        e->mapped = NO;
        e->inCount = 0;
        e->outCount = 0;
    }
    h->cacheCount = 0;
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
    h->modelRef = CFBridgingRetain(model);
    h->tempDirRef = CFBridgingRetain(tmp);
    h->reqClassRef = CFBridgingRetain(r);
    h->surfClassRef = CFBridgingRetain(s);
    h->emptyOptsRef = CFBridgingRetain(@{});
    h->canMapIOSurfaces = [model respondsToSelector:@selector(mapIOSurfacesWithRequest:cacheInference:error:)];
    h->cacheLock = OS_UNFAIR_LOCK_INIT;
    if (outStatus) *outStatus = RNBStatusOK;
    return h;
}

NSString *rnb_model_temp_dir(RNBModelHandle *h) { return h ? (__bridge NSString *)h->tempDirRef : nil; }

RNBStatus rnb_model_load(RNBModelHandle *h, unsigned int qos, NSString **outError) {
    if (!h || !h->modelRef) return RNBStatusInvalidState;
    id model = (__bridge id)h->modelRef;
    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        model, @selector(loadWithQoS:options:error:), qos, (__bridge id)h->emptyOptsRef, &err);
    if (!ok) {
        if (outError) *outError = rnb_err(err, @"loadWithQoS returned NO");
        return RNBStatusLoadFailed;
    }

    // Cache direct-eval client + inner _ANEModel after load so hot-path evaluate bypasses XPC wrapper overhead.
    os_unfair_lock_lock(&h->cacheLock);
    if (h->clientRef) { CFRelease(h->clientRef); h->clientRef = NULL; }
    if (h->innerModelRef) { CFRelease(h->innerModelRef); h->innerModelRef = NULL; }
    h->canDirectEval = NO;
    if ([model respondsToSelector:@selector(sharedConnection)] && [model respondsToSelector:@selector(model)]) {
        id client = ((id(*)(id, SEL))objc_msgSend)(model, @selector(sharedConnection));
        id inner = ((id(*)(id, SEL))objc_msgSend)(model, @selector(model));
        if (client && inner && [client respondsToSelector:@selector(doEvaluateDirectWithModel:options:request:qos:error:)]) {
            h->clientRef = CFBridgingRetain(client);
            h->innerModelRef = CFBridgingRetain(inner);
            h->canDirectEval = YES;
        }
    }
    os_unfair_lock_unlock(&h->cacheLock);
    return RNBStatusOK;
}

static id rnb_build_request(
    Class surfCls, Class reqCls,
    const IOSurfaceRef *inS, NSUInteger inCount,
    const IOSurfaceRef *outS, NSUInteger outCount,
    NSString **outError
) {
    NSMutableArray *ins = [NSMutableArray arrayWithCapacity:inCount];
    NSMutableArray *inIdx = [NSMutableArray arrayWithCapacity:inCount];
    for (NSUInteger i = 0; i < inCount; i++) {
        id obj = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(surfCls, @selector(objectWithIOSurface:), inS[i]);
        if (!obj) { if (outError) *outError = @"objectWithIOSurface returned nil"; return nil; }
        [ins addObject:obj]; [inIdx addObject:@(i)];
    }
    NSMutableArray *outs = [NSMutableArray arrayWithCapacity:outCount];
    NSMutableArray *outIdx = [NSMutableArray arrayWithCapacity:outCount];
    for (NSUInteger i = 0; i < outCount; i++) {
        id obj = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(surfCls, @selector(objectWithIOSurface:), outS[i]);
        if (!obj) { if (outError) *outError = @"objectWithIOSurface returned nil"; return nil; }
        [outs addObject:obj]; [outIdx addObject:@(i)];
    }
    id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
        reqCls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        ins, inIdx, outs, outIdx, nil, nil, @0);
    if (!req && outError) *outError = @"Request creation returned nil";
    return req;
}

static BOOL rnb_entry_matches(
    const RNBRequestCacheEntry *e,
    const IOSurfaceRef *inS, NSUInteger inCount,
    const IOSurfaceRef *outS, NSUInteger outCount
) {
    if (e->inCount != inCount || e->outCount != outCount) return NO;
    for (NSUInteger i = 0; i < inCount; i++) {
        if (e->inSurfs[i] != inS[i]) return NO;
    }
    for (NSUInteger i = 0; i < outCount; i++) {
        if (e->outSurfs[i] != outS[i]) return NO;
    }
    return YES;
}

RNBStatus rnb_model_evaluate_surfaces(
    RNBModelHandle *h,
    const IOSurfaceRef *inS,
    NSUInteger inCount,
    const IOSurfaceRef *outS,
    NSUInteger outCount,
    unsigned int qos,
    NSString **outError
) {
    if (!h || !h->modelRef) return RNBStatusInvalidState;
    id model = (__bridge id)h->modelRef;
    id emptyOpts = (__bridge id)h->emptyOptsRef;
    id req = nil;
    BOOL useDirect = NO;
    id client = nil;
    id innerModel = nil;

    if (inCount <= RNB_MAX_IO_SURFACES && outCount <= RNB_MAX_IO_SURFACES) {
        os_unfair_lock_lock(&h->cacheLock);
        for (NSUInteger i = 0; i < h->cacheCount; i++) {
            if (rnb_entry_matches(&h->cache[i], inS, inCount, outS, outCount)) {
                req = (__bridge id)h->cache[i].reqRef;
                break;
            }
        }
        useDirect = h->canDirectEval && h->clientRef != NULL && h->innerModelRef != NULL;
        if (useDirect) {
            client = (__bridge id)h->clientRef;
            innerModel = (__bridge id)h->innerModelRef;
        }
        os_unfair_lock_unlock(&h->cacheLock);

        if (!req) {
            @autoreleasepool {
                Class surfCls = (__bridge Class)h->surfClassRef;
                Class reqCls = (__bridge Class)h->reqClassRef;
                id built = rnb_build_request(surfCls, reqCls, inS, inCount, outS, outCount, outError);
                if (!built) return RNBStatusRequestFailed;

                BOOL mapped = NO;
                if (h->canMapIOSurfaces) {
                    NSError *mapErr = nil;
                    mapped = ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(
                        model, @selector(mapIOSurfacesWithRequest:cacheInference:error:), built, YES, &mapErr);
                }

                os_unfair_lock_lock(&h->cacheLock);
                // Re-check for race before inserting
                for (NSUInteger i = 0; i < h->cacheCount; i++) {
                    if (rnb_entry_matches(&h->cache[i], inS, inCount, outS, outCount)) {
                        req = (__bridge id)h->cache[i].reqRef;
                        break;
                    }
                }
                if (!req) {
                    if (h->cacheCount < RNB_REQUEST_CACHE_CAP) {
                        RNBRequestCacheEntry *slot = &h->cache[h->cacheCount++];
                        slot->inCount = inCount;
                        slot->outCount = outCount;
                        for (NSUInteger i = 0; i < inCount; i++) slot->inSurfs[i] = inS[i];
                        for (NSUInteger i = 0; i < outCount; i++) slot->outSurfs[i] = outS[i];
                        slot->reqRef = CFBridgingRetain(built);
                        slot->mapped = mapped;
                        req = (__bridge id)slot->reqRef;
                    } else {
                        // Cache full: use transiently and unmap after eval if mapped
                        if (mapped && [model respondsToSelector:@selector(unmapIOSurfacesWithRequest:)]) {
                            ((void(*)(id, SEL, id))objc_msgSend)(model, @selector(unmapIOSurfacesWithRequest:), built);
                        }
                        req = built;
                    }
                } else if (mapped && [model respondsToSelector:@selector(unmapIOSurfacesWithRequest:)]) {
                    ((void(*)(id, SEL, id))objc_msgSend)(model, @selector(unmapIOSurfacesWithRequest:), built);
                }
                os_unfair_lock_unlock(&h->cacheLock);
            }
        }
    } else {
        Class surfCls = (__bridge Class)h->surfClassRef;
        Class reqCls = (__bridge Class)h->reqClassRef;
        req = rnb_build_request(surfCls, reqCls, inS, inCount, outS, outCount, outError);
        if (!req) return RNBStatusRequestFailed;
    }

    NSError *err = nil;
    if (useDirect) {
        BOOL ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError **))objc_msgSend)(
            client, @selector(doEvaluateDirectWithModel:options:request:qos:error:),
            innerModel, emptyOpts, req, qos, &err);
        if (ok) return RNBStatusOK;
        // Direct path failed — gracefully fall back to standard evaluateWithQoS and disable direct path for this model.
        os_unfair_lock_lock(&h->cacheLock);
        h->canDirectEval = NO;
        os_unfair_lock_unlock(&h->cacheLock);
        err = nil;
    }

    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        model, @selector(evaluateWithQoS:options:request:error:), qos, emptyOpts, req, &err);
    if (!ok && outError) *outError = rnb_err(err, @"evaluateWithQoS returned NO");
    return ok ? RNBStatusOK : RNBStatusEvaluateFailed;
}

RNBStatus rnb_model_evaluate(RNBModelHandle *h, NSArray<NSValue *> *inS, NSArray<NSValue *> *outS, unsigned int qos, NSString **outError) {
    NSUInteger nIn = inS.count, nOut = outS.count;
    if (nIn <= RNB_MAX_IO_SURFACES && nOut <= RNB_MAX_IO_SURFACES) {
        IOSurfaceRef inBuf[RNB_MAX_IO_SURFACES];
        IOSurfaceRef outBuf[RNB_MAX_IO_SURFACES];
        for (NSUInteger i = 0; i < nIn; i++) inBuf[i] = (IOSurfaceRef)inS[i].pointerValue;
        for (NSUInteger i = 0; i < nOut; i++) outBuf[i] = (IOSurfaceRef)outS[i].pointerValue;
        return rnb_model_evaluate_surfaces(h, inBuf, nIn, outBuf, nOut, qos, outError);
    }
    IOSurfaceRef *inBuf = (IOSurfaceRef *)malloc(sizeof(IOSurfaceRef) * (nIn ? nIn : 1));
    IOSurfaceRef *outBuf = (IOSurfaceRef *)malloc(sizeof(IOSurfaceRef) * (nOut ? nOut : 1));
    for (NSUInteger i = 0; i < nIn; i++) inBuf[i] = (IOSurfaceRef)inS[i].pointerValue;
    for (NSUInteger i = 0; i < nOut; i++) outBuf[i] = (IOSurfaceRef)outS[i].pointerValue;
    RNBStatus st = rnb_model_evaluate_surfaces(h, inBuf, nIn, outBuf, nOut, qos, outError);
    free(inBuf);
    free(outBuf);
    return st;
}

RNBStatus rnb_model_unload(RNBModelHandle *h, unsigned int qos, NSString **outError) {
    if (!h || !h->modelRef) return RNBStatusInvalidState;
    os_unfair_lock_lock(&h->cacheLock);
    rnb_clear_request_cache_locked(h, YES);
    if (h->clientRef) { CFRelease(h->clientRef); h->clientRef = NULL; }
    if (h->innerModelRef) { CFRelease(h->innerModelRef); h->innerModelRef = NULL; }
    h->canDirectEval = NO;
    os_unfair_lock_unlock(&h->cacheLock);

    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)((__bridge id)h->modelRef, @selector(unloadWithQoS:error:), qos, &err);
    if (!ok && outError) *outError = rnb_err(err, @"unloadWithQoS returned NO");
    return ok ? RNBStatusOK : RNBStatusUnloadFailed;
}

void rnb_model_destroy(RNBModelHandle *h, BOOL removeTempDir) {
    if (!h) return;
    os_unfair_lock_lock(&h->cacheLock);
    rnb_clear_request_cache_locked(h, NO);
    if (h->clientRef) { CFRelease(h->clientRef); h->clientRef = NULL; }
    if (h->innerModelRef) { CFRelease(h->innerModelRef); h->innerModelRef = NULL; }
    os_unfair_lock_unlock(&h->cacheLock);

    if (removeTempDir && h->tempDirRef) [[NSFileManager defaultManager] removeItemAtPath:(__bridge NSString *)h->tempDirRef error:nil];
    if (h->modelRef) CFRelease(h->modelRef);
    if (h->tempDirRef) CFRelease(h->tempDirRef);
    if (h->reqClassRef) CFRelease(h->reqClassRef);
    if (h->surfClassRef) CFRelease(h->surfClassRef);
    if (h->emptyOptsRef) CFRelease(h->emptyOptsRef);
    free(h);
}

id rnb_shared_event_from_mach_port(uint32_t machPort) {
    if (machPort == 0) return nil;
    Class seCls = NSClassFromString(@"IOSurfaceSharedEvent");
    if (!seCls || ![seCls instancesRespondToSelector:@selector(initWithMachPort:)]) return nil;
    return ((id(*)(id, SEL, uint32_t))objc_msgSend)([seCls alloc], @selector(initWithMachPort:), machPort);
}

uint32_t rnb_mach_port_from_mtl_shared_event_handle(id handle) {
    if (!handle || ![handle respondsToSelector:@selector(eventPort)]) return 0;
    return ((uint32_t(*)(id, SEL))objc_msgSend)(handle, @selector(eventPort));
}
