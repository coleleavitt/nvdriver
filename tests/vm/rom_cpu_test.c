/* SPDX-License-Identifier: MIT */
/* Actual Linux CPU-only source storage; not firmware DMA backing. */
#include <linux/kernel.h>
#include <linux/string.h>
#include "rom_buffer.h"
int vm_rom_cpu_test(void);
int vm_rom_cpu_test(void)
{
    const size_t bytes=0x80001;
    volatile u8 *buffer;
    size_t i;
    unsigned int checks=0;
#define CPU_CHECK(p) do {if(!(p))panic("NV_RS_VM_FAIL CPU-ROM line%d",__LINE__);checks++;}while(0)
    CPU_CHECK(!nv_rs_rom_buffer_alloc(0));
    CPU_CHECK(!nv_rs_rom_buffer_alloc((size_t)U32_MAX+1));
    buffer=nv_rs_rom_buffer_alloc(bytes);
    CPU_CHECK(buffer!=NULL);
    CPU_CHECK(!memchr_inv((const void *)buffer,0,bytes));
    for(i=0;i<bytes;i++)buffer[i]=(u8)(i*13+97);
    for(i=0;i<bytes;i++) {
        if(buffer[i]!=(u8)(i*13+97))panic("NV_RS_VM_FAIL CPU-ROM data");
    }
    checks++;
    nv_rs_rom_buffer_free((void *)buffer);
    return checks;
}
