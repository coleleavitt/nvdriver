/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_UVM_BRIDGE_EXPORTS_H
#define NV_RS_UVM_BRIDGE_EXPORTS_H

#include "nv_uvm_abi.h"

/* Prototypes for all 81 exported nvUvmInterface* symbols (-Wmissing-prototypes on Linux 6.8+). */
NV_STATUS nvUvmInterfaceRegisterUvmCallbacks(struct UvmOpsUvmEvents *importedUvmOps);
void nvUvmInterfaceDeRegisterUvmOps(void);
NV_STATUS nvUvmInterfaceRegisterGpu(const NvProcessorUuid *gpuUuid, UvmGpuPlatformInfo *gpuInfo);
void nvUvmInterfaceUnregisterGpu(const NvProcessorUuid *gpuUuid);
NV_STATUS nvUvmInterfaceSessionCreate(uvmGpuSessionHandle *session, UvmPlatformInfo *platformInfo);
NV_STATUS nvUvmInterfaceSessionDestroy(uvmGpuSessionHandle session);
NV_STATUS nvUvmInterfaceDeviceCreate(uvmGpuSessionHandle session, const UvmGpuInfo *pGpuInfo, const NvProcessorUuid *gpuUuid, uvmGpuDeviceHandle *device, NvBool bCreateSmcPartition);
void nvUvmInterfaceDeviceDestroy(uvmGpuDeviceHandle device);
NV_STATUS nvUvmInterfaceDupAddressSpace(uvmGpuDeviceHandle device, NvHandle hUserClient, NvHandle hUserVASpace, uvmGpuAddressSpaceHandle *vaSpace, UvmGpuAddressSpaceInfo *vaSpaceInfo);
NV_STATUS nvUvmInterfaceAddressSpaceCreate(uvmGpuDeviceHandle device, unsigned long long vaBase, unsigned long long vaSize, NvBool enableAts, uvmGpuAddressSpaceHandle *vaSpace, UvmGpuAddressSpaceInfo *vaSpaceInfo);
void nvUvmInterfaceAddressSpaceDestroy(uvmGpuAddressSpaceHandle vaSpace);
NV_STATUS nvUvmInterfaceMemoryAllocFB(uvmGpuAddressSpaceHandle vaSpace, NvLength length, UvmGpuPointer *gpuPointer, UvmGpuAllocInfo *allocInfo);
NV_STATUS nvUvmInterfaceMemoryAllocSys(uvmGpuAddressSpaceHandle vaSpace, NvLength length, UvmGpuPointer *gpuPointer, UvmGpuAllocInfo *allocInfo);
NV_STATUS nvUvmInterfaceGetP2PCaps(uvmGpuDeviceHandle device1, uvmGpuDeviceHandle device2, UvmGpuP2PCapsParams *p2pCapsParams);
NV_STATUS nvUvmInterfaceGetPmaObject(uvmGpuDeviceHandle device, void **pPma, const UvmPmaStatistics **pPmaPubStats);
NV_STATUS nvUvmInterfacePmaRegisterEvictionCallbacks(void *pPma, uvmPmaEvictPagesCallback evictPages, uvmPmaEvictRangeCallback evictRange, void *callbackData);
void nvUvmInterfacePmaUnregisterEvictionCallbacks(void *pPma);
NV_STATUS nvUvmInterfacePmaAllocPages(void *pPma, NvLength pageCount, NvU64 pageSize, UvmPmaAllocationOptions *pPmaAllocOptions, NvU64 *pPages);
NV_STATUS nvUvmInterfacePmaPinPages(void *pPma, NvU64 *pPages, NvLength pageCount, NvU64 pageSize, NvU32 flags);
void nvUvmInterfaceMemoryFree(uvmGpuAddressSpaceHandle vaSpace, UvmGpuPointer gpuPointer);
void nvUvmInterfacePmaFreePages(void *pPma, NvU64 *pPages, NvLength pageCount, NvU64 pageSize, NvU32 flags);
NV_STATUS nvUvmInterfaceMemoryCpuMap(uvmGpuAddressSpaceHandle vaSpace, UvmGpuPointer gpuPointer, NvLength length, void **cpuPtr, NvU64 pageSize);
void nvUvmInterfaceMemoryCpuUnMap(uvmGpuAddressSpaceHandle vaSpace, void *cpuPtr);
NV_STATUS nvUvmInterfaceTsgAllocate(uvmGpuAddressSpaceHandle vaSpace, const UvmGpuTsgAllocParams *allocParams, uvmGpuTsgHandle *tsg);
void nvUvmInterfaceTsgDestroy(uvmGpuTsgHandle tsg);
NV_STATUS nvUvmInterfaceChannelAllocate(const uvmGpuTsgHandle tsg, const UvmGpuChannelAllocParams *allocParams, uvmGpuChannelHandle *channel, UvmGpuChannelInfo *channelInfo);
void nvUvmInterfaceChannelDestroy(uvmGpuChannelHandle channel);
NV_STATUS nvUvmInterfaceQueryCaps(uvmGpuDeviceHandle device, UvmGpuCaps *caps);
NV_STATUS nvUvmInterfaceQueryCopyEnginesCaps(uvmGpuDeviceHandle device, UvmGpuCopyEnginesCaps *caps);
NV_STATUS nvUvmInterfaceGetGpuInfo(const NvProcessorUuid *gpuUuid, const UvmGpuClientInfo *pGpuClientInfo, UvmGpuInfo *pGpuInfo);
NV_STATUS nvUvmInterfaceServiceDeviceInterruptsRM(uvmGpuDeviceHandle device);
NV_STATUS nvUvmInterfaceSetPageDirectory(uvmGpuAddressSpaceHandle vaSpace, NvU64 physAddress, unsigned numEntries, NvBool bVidMemAperture, NvU32 pasid, NvU64 *dmaAddress);
NV_STATUS nvUvmInterfaceUnsetPageDirectory(uvmGpuAddressSpaceHandle vaSpace);
NV_STATUS nvUvmInterfaceDupAllocation(uvmGpuAddressSpaceHandle srcVaSpace, NvU64 srcAddress, uvmGpuAddressSpaceHandle dstVaSpace, NvU64 dstVaAlignment, NvU64 *dstAddress);
NV_STATUS nvUvmInterfaceDupMemory(uvmGpuDeviceHandle device, NvHandle hClient, NvHandle hPhysMemory, NvHandle *hDupMemory, UvmGpuMemoryInfo *pGpuMemoryInfo);
NV_STATUS nvUvmInterfaceFreeDupedHandle(uvmGpuDeviceHandle device, NvHandle hPhysHandle);
NV_STATUS nvUvmInterfaceGetFbInfo(uvmGpuDeviceHandle device, UvmGpuFbInfo *fbInfo);
NV_STATUS nvUvmInterfaceGetEccInfo(uvmGpuDeviceHandle device, UvmGpuEccInfo *eccInfo);
NV_STATUS nvUvmInterfaceOwnPageFaultIntr(uvmGpuDeviceHandle device, NvBool bOwnInterrupts);
NV_STATUS nvUvmInterfaceInitFaultInfo(uvmGpuDeviceHandle device, UvmGpuFaultInfo *pFaultInfo);
NV_STATUS nvUvmInterfaceInitAccessCntrInfo(uvmGpuDeviceHandle device, UvmGpuAccessCntrInfo *pAccessCntrInfo, NvU32 accessCntrIndex);
NV_STATUS nvUvmInterfaceEnableAccessCntr(uvmGpuDeviceHandle device, UvmGpuAccessCntrInfo *pAccessCntrInfo, const UvmGpuAccessCntrConfig *pAccessCntrConfig);
NV_STATUS nvUvmInterfaceDestroyFaultInfo(uvmGpuDeviceHandle device, UvmGpuFaultInfo *pFaultInfo);
NV_STATUS nvUvmInterfaceHasPendingNonReplayableFaults(UvmGpuFaultInfo *pFaultInfo, NvBool *hasPendingFaults);
NV_STATUS nvUvmInterfaceGetNonReplayableFaults(UvmGpuFaultInfo *pFaultInfo, void *pFaultBuffer, NvU32 *numFaults);
NV_STATUS nvUvmInterfaceFlushReplayableFaultBuffer(UvmGpuFaultInfo *pFaultInfo, NvBool bCopyAndFlush);
NV_STATUS nvUvmInterfaceTogglePrefetchFaults(UvmGpuFaultInfo *pFaultInfo, NvBool bEnable);
NV_STATUS nvUvmInterfaceDestroyAccessCntrInfo(uvmGpuDeviceHandle device, UvmGpuAccessCntrInfo *pAccessCntrInfo);
NV_STATUS nvUvmInterfaceDisableAccessCntr(uvmGpuDeviceHandle device, UvmGpuAccessCntrInfo *pAccessCntrInfo);
NV_STATUS nvUvmInterfaceAccessBitsBufAlloc(uvmGpuDeviceHandle device, UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo);
NV_STATUS nvUvmInterfaceAccessBitsBufFree(uvmGpuDeviceHandle device, UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo);
NV_STATUS nvUvmInterfaceAccessBitsDump(uvmGpuDeviceHandle device, UvmGpuAccessBitsBufferAlloc *pAccessBitsInfo, UVM_ACCESS_BITS_DUMP_MODE mode);
NV_STATUS nvUvmInterfaceRegisterUvmEvents(struct UvmEventsLinux *importedEvents);
void nvUvmInterfaceDeRegisterUvmEvents(void);
NV_STATUS nvUvmInterfaceGetNvlinkInfo(uvmGpuDeviceHandle device, UvmGpuNvlinkInfo *nvlinkInfo);
NV_STATUS nvUvmInterfaceP2pObjectCreate(uvmGpuDeviceHandle device1, uvmGpuDeviceHandle device2, NvHandle *hP2pObject);
void nvUvmInterfaceP2pObjectDestroy(uvmGpuSessionHandle session, NvHandle hP2pObject);
NV_STATUS nvUvmInterfaceGetExternalAllocPtes(uvmGpuAddressSpaceHandle vaSpace, NvHandle hDupedMemory, NvU64 offset, NvU64 size, UvmGpuExternalMappingInfo *gpuExternalMappingInfo);
NV_STATUS nvUvmInterfaceGetExternalAllocPhysAddrs(uvmGpuAddressSpaceHandle vaSpace, NvHandle hDupedMemory, NvU64 offset, NvU64 size, UvmGpuExternalPhysAddrInfo *gpuExternalPhysAddrInfo);
NV_STATUS nvUvmInterfaceRetainChannel(uvmGpuAddressSpaceHandle vaSpace, NvHandle hClient, NvHandle hChannel, void **retainedChannel, UvmGpuChannelInstanceInfo *channelInstanceInfo);
NV_STATUS nvUvmInterfaceBindChannelResources(void *retainedChannel, UvmGpuChannelResourceBindParams *channelResourceBindParams);
void nvUvmInterfaceReleaseChannel(void *retainedChannel);
void nvUvmInterfaceStopChannel(void *retainedChannel, NvBool bImmediate);
NV_STATUS nvUvmInterfaceGetChannelResourcePtes(uvmGpuAddressSpaceHandle vaSpace, NvP64 resourceDescriptor, NvU64 offset, NvU64 size, UvmGpuExternalMappingInfo *externalMappingInfo);
NV_STATUS nvUvmInterfaceReportNonReplayableFault(uvmGpuDeviceHandle device, const void *pFaultPacket);
NV_STATUS nvUvmInterfacePagingChannelAllocate(uvmGpuDeviceHandle device, const UvmGpuPagingChannelAllocParams *allocParams, UvmGpuPagingChannelHandle *channel, UvmGpuPagingChannelInfo *channelInfo);
void nvUvmInterfacePagingChannelDestroy(UvmGpuPagingChannelHandle channel);
NV_STATUS nvUvmInterfacePagingChannelsMap(uvmGpuAddressSpaceHandle srcVaSpace, UvmGpuPointer srcAddress, uvmGpuDeviceHandle device, NvU64 *dstAddress);
void nvUvmInterfacePagingChannelsUnmap(uvmGpuAddressSpaceHandle srcVaSpace, UvmGpuPointer srcAddress, uvmGpuDeviceHandle device);
NV_STATUS nvUvmInterfacePagingChannelPushStream(UvmGpuPagingChannelHandle channel, char *methodStream, NvU32 methodStreamSize);
void nvUvmInterfaceReportFatalError(NV_STATUS error);
NV_STATUS nvUvmInterfaceCslInitContext(UvmCslContext *uvmCslContext, uvmGpuChannelHandle channel);
void nvUvmInterfaceDeinitCslContext(UvmCslContext *uvmCslContext);
NV_STATUS nvUvmInterfaceCslRotateKey(UvmCslContext *contextList[], NvU32 contextListCount);
NV_STATUS nvUvmInterfaceCslRotateIv(UvmCslContext *uvmCslContext, UvmCslOperation operation);
NV_STATUS nvUvmInterfaceCslEncrypt(UvmCslContext *uvmCslContext, NvU32 bufferSize, NvU8 const *inputBuffer, UvmCslIv *encryptIv, NvU8 *outputBuffer, NvU8 *authTagBuffer);
NV_STATUS nvUvmInterfaceCslDecrypt(UvmCslContext *uvmCslContext, NvU32 bufferSize, NvU8 const *inputBuffer, UvmCslIv const *decryptIv, NvU32 keyRotationId, NvU8 *outputBuffer, NvU8 const *addAuthData, NvU32 addAuthDataSize, NvU8 const *authTagBuffer);
NV_STATUS nvUvmInterfaceCslSign(UvmCslContext *uvmCslContext, NvU32 bufferSize, NvU8 const *inputBuffer, NvU8 *authTagBuffer);
NV_STATUS nvUvmInterfaceCslQueryMessagePool(UvmCslContext *uvmCslContext, UvmCslOperation operation, NvU64 *messageNum);
NV_STATUS nvUvmInterfaceCslIncrementIv(UvmCslContext *uvmCslContext, UvmCslOperation operation, NvU64 increment, UvmCslIv *iv);
NV_STATUS nvUvmInterfaceCslLogEncryption(UvmCslContext *uvmCslContext, UvmCslOperation operation, NvU32 bufferSize);

/* Shared kernel-compat export for stock nvidia-uvm.ko / nvidia-drm.ko on Linux 6.4+. */
struct vm_area_struct;
void nv_vma_start_write(struct vm_area_struct *vma);

#endif /* NV_RS_UVM_BRIDGE_EXPORTS_H */
