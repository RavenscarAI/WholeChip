// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

NS_ASSUME_NONNULL_BEGIN

/// Result status returned by the dynamic runtime shim.
typedef NS_ENUM(NSInteger, RNBStatus) {
    RNBStatusOK = 0,
    RNBStatusFrameworkLoadFailed = 1,
    RNBStatusClassMissing = 2,
    RNBStatusSelectorMissing = 3,
    RNBStatusDescriptorFailed = 4,
    RNBStatusModelCreateFailed = 5,
    RNBStatusCompileFailed = 6,
    RNBStatusLoadFailed = 7,
    RNBStatusRequestFailed = 8,
    RNBStatusEvaluateFailed = 9,
    RNBStatusUnloadFailed = 10,
    RNBStatusTempDirFailed = 11,
    RNBStatusInvalidState = 12,
};

/// Resolves private runtime classes and checks required selectors by name.
RNBStatus rnb_probe_framework(
    const char *frameworkPath,
    NSString * _Nullable * _Nullable missingItem,
    NSString * _Nullable * _Nullable errorDetail
);

/// Opaque compiled in-memory model handle.
typedef struct RNBModelHandle RNBModelHandle;

/// Compiles and prepares a model from UTF-8 MIL text and optional named weight blobs.
/// `weights` maps relative paths (e.g. "weights/w.bin") to NSData payloads.
RNBModelHandle * _Nullable rnb_model_compile(
    const char *frameworkPath,
    NSData *milData,
    NSDictionary<NSString *, NSData *> *weights,
    unsigned int qos,
    RNBStatus *outStatus,
    NSString * _Nullable * _Nullable outError
);

/// Returns the temporary compilation directory path used by the model.
NSString * _Nullable rnb_model_temp_dir(RNBModelHandle *handle);

/// Loads the compiled model onto the accelerator.
RNBStatus rnb_model_load(
    RNBModelHandle *handle,
    unsigned int qos,
    NSString * _Nullable * _Nullable outError
);

/// Evaluates the loaded model with ordered input and output IOSurface arrays.
RNBStatus rnb_model_evaluate(
    RNBModelHandle *handle,
    NSArray<NSValue *> *inputSurfaces,
    NSArray<NSValue *> *outputSurfaces,
    unsigned int qos,
    NSString * _Nullable * _Nullable outError
);

/// Unloads the compiled model from the accelerator.
RNBStatus rnb_model_unload(
    RNBModelHandle *handle,
    unsigned int qos,
    NSString * _Nullable * _Nullable outError
);

/// Releases the handle and optionally removes its temporary directory.
void rnb_model_destroy(RNBModelHandle *handle, BOOL removeTempDir);

NS_ASSUME_NONNULL_END
