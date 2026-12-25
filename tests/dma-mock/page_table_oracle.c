/* Formula from exact580 Volta UVM helpers, evaluated with shipped hwref macros. */
#ifdef __KERNEL__
#include <linux/types.h>
typedef u64 uint64_t;
typedef u32 uint32_t;
#define UINT64_C(x) x##ULL
#else
#include <stdint.h>
#endif
#include "volta_dev_mmu.h"
#define FIELD(p,t,f) NV##p##_##t##_##f
#define SIZE_(f) ((1?f)-(0?f)+1)
#define HWSIZE(p,t,f) SIZE_(FIELD(p,t,f))
#define HWMASK64(p,t,f) ((UINT64_C(1)<<HWSIZE(p,t,f))-1)
#define HWVALUE64(p,t,f,v) (((uint64_t)(v)&HWMASK64(p,t,f))<<((0?FIELD(p,t,f))%64))
#define HWCONST64(p,t,f,c) HWVALUE64(p,t,f,NV##p##_##t##_##f##_##c)
uint64_t fixture_volta_sys_pde(uint64_t address, unsigned depth, unsigned ats);
uint64_t fixture_volta_small_sys_pde(uint64_t address);
uint64_t fixture_volta_video_pte(uint64_t address);
uint64_t fixture_ramin_base_low(uint64_t address);
uint64_t fixture_ramin_base_high(uint64_t address);
uint64_t fixture_volta_fault_sys_pte(uint64_t address);
uint64_t fixture_bar2_instance_low(uint64_t address, unsigned big64, unsigned volatile_root);
uint64_t fixture_volta_sparse_pte(void);
void fixture_small_vm_instance(uint64_t root, uint64_t limit, unsigned char *bytes);
uint64_t fixture_small_vm_pte(uint64_t address, unsigned readonly);
uint64_t fixture_volta_sys_pde(uint64_t address,unsigned depth,unsigned ats){
 uint64_t bits=HWCONST64(_MMU_VER2,PDE,IS_PDE,TRUE)|HWCONST64(_MMU_VER2,PDE,VOL,TRUE)|HWCONST64(_MMU_VER2,PDE,APERTURE,SYSTEM_COHERENT_MEMORY)|HWVALUE64(_MMU_VER2,PDE,ADDRESS_SYS,address>>NV_MMU_VER2_PDE_ADDRESS_SHIFT);
 if(ats&&depth==2)bits|=HWCONST64(_MMU_VER2,PDE,NO_ATS,TRUE);
 return bits;
}
uint64_t fixture_volta_small_sys_pde(uint64_t address){return HWCONST64(_MMU_VER2,DUAL_PDE,VOL_SMALL,TRUE)|HWCONST64(_MMU_VER2,DUAL_PDE,APERTURE_SMALL,SYSTEM_COHERENT_MEMORY)|HWVALUE64(_MMU_VER2,DUAL_PDE,ADDRESS_SMALL_SYS,address>>NV_MMU_VER2_DUAL_PDE_ADDRESS_SHIFT);}
uint64_t fixture_volta_video_pte(uint64_t address){
 uint64_t shifted=address>>NV_MMU_VER2_PTE_ADDRESS_SHIFT;
 return HWCONST64(_MMU_VER2,PTE,VALID,TRUE)|HWCONST64(_MMU_VER2,PTE,APERTURE,VIDEO_MEMORY)|HWVALUE64(_MMU_VER2,PTE,ADDRESS_VID,shifted&HWMASK64(_MMU_VER2,PTE,ADDRESS_VID))|HWVALUE64(_MMU_VER2,PTE,COMPTAGLINE,shifted>>HWSIZE(_MMU_VER2,PTE,ADDRESS_VID))|HWVALUE64(_MMU_VER2,PTE,KIND,NV_MMU_PTE_KIND_PITCH);
}

#include "gp100_dev_ram.h"
#include "gv100_dev_ram.h"
#define RAMNUM(field,value) (((uint64_t)(value)&((UINT64_C(1)<<((1?field)-(0?field)+1))-1))<<((0?field)%32))
uint64_t fixture_ramin_base_low(uint64_t address){return RAMNUM(NV_RAMIN_PAGE_DIR_BASE_LO,address>>12)|RAMNUM(NV_RAMIN_PAGE_DIR_BASE_TARGET,NV_RAMIN_PAGE_DIR_BASE_TARGET_SYS_MEM_COHERENT)|RAMNUM(NV_RAMIN_USE_NEW_PT_FORMAT,1)|RAMNUM(NV_RAMIN_BIG_PAGE_SIZE,1)|RAMNUM(NV_RAMIN_PAGE_DIR_BASE_FAULT_REPLAY_TEX,1)|RAMNUM(NV_RAMIN_PAGE_DIR_BASE_FAULT_REPLAY_GCC,1);}
uint64_t fixture_ramin_base_high(uint64_t address){return RAMNUM(NV_RAMIN_PAGE_DIR_BASE_HI,address>>32);}
/* Actual RM format2 fault template: default zero rights/kind bits, valid,
 * coherent system aperture and volatile for selected closed GV100 byte468=1. */
uint64_t fixture_volta_fault_sys_pte(uint64_t address){
 return HWCONST64(_MMU_VER2,PTE,VALID,TRUE)|HWCONST64(_MMU_VER2,PTE,VOL,TRUE)|HWCONST64(_MMU_VER2,PTE,APERTURE,SYSTEM_COHERENT_MEMORY)|HWVALUE64(_MMU_VER2,PTE,ADDRESS_SYS,address>>NV_MMU_VER2_PTE_ADDRESS_SHIFT)|HWVALUE64(_MMU_VER2,PTE,KIND,NV_MMU_PTE_KIND_PITCH);
}
uint64_t fixture_bar2_instance_low(uint64_t address,unsigned big64,unsigned volatile_root){
 return RAMNUM(NV_RAMIN_PAGE_DIR_BASE_LO,address>>12)|RAMNUM(NV_RAMIN_PAGE_DIR_BASE_TARGET,NV_RAMIN_PAGE_DIR_BASE_TARGET_SYS_MEM_COHERENT)|RAMNUM(NV_RAMIN_PAGE_DIR_BASE_VOL,volatile_root)|RAMNUM(NV_RAMIN_USE_NEW_PT_FORMAT,1)|RAMNUM(NV_RAMIN_BIG_PAGE_SIZE,big64);
}
uint64_t fixture_volta_sparse_pte(void){return HWCONST64(_MMU_VER2,PTE,VOL,TRUE);}

/* Pinned Linux5.15 gp100/gv100 join algorithm, using exact580 hwref field
 * packing above. This is a primary-source hardware-layout oracle, not proof
 * that the proprietary constructor chooses this minimal mapping policy. */
void fixture_small_vm_instance(uint64_t root,uint64_t limit,unsigned char *bytes){
 uint32_t *w=(uint32_t*)bytes;
 unsigned i;
 for(i=0;i<0x1000/4;i++)w[i]=0;
 w[0x200/4]=(uint32_t)fixture_bar2_instance_low(root,1,1);
 w[0x204/4]=(uint32_t)(root>>32);
 w[0x208/4]=(uint32_t)(limit-1);w[0x20c/4]=(uint32_t)((limit-1)>>32);
 for(i=0;i<64;i++){
  w[(0x2a0+i*0x10)/4]=i?1:w[0x200/4];
  w[(0x2a4+i*0x10)/4]=i?1:w[0x204/4];
 }
 w[0x298/4]=1;
}
uint64_t fixture_small_vm_pte(uint64_t address,unsigned readonly){
 return HWCONST64(_MMU_VER2,PTE,VALID,TRUE)|HWCONST64(_MMU_VER2,PTE,APERTURE,SYSTEM_COHERENT_MEMORY)|HWVALUE64(_MMU_VER2,PTE,ADDRESS_SYS,address>>NV_MMU_VER2_PTE_ADDRESS_SHIFT)|HWVALUE64(_MMU_VER2,PTE,READ_ONLY,readonly)|HWCONST64(_MMU_VER2,PTE,ATOMIC_DISABLE,TRUE);
}
