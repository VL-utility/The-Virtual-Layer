#ifndef VL_RV32_VM_H
#define VL_RV32_VM_H

#include <stddef.h>
#include <stdint.h>

#define VL_RV_MEM_SIZE (256u * 1024u)
#define VL_RV_CAPSULE_MAX 2304u

typedef enum {
    VL_LIFT_NONE = 0,
    VL_LIFT_Z2_32_AFFINE = 1,
    VL_LIFT_F2_LINEAR = 2,
    VL_LIFT_REFUSED_MIXED_RING = 3,
    VL_LIFT_REFUSED_NONAFFINE = 4,
    VL_LIFT_REFUSED_MEMORY_OR_SYS = 5
} VlLiftKind;

typedef struct {
    uint32_t r[32];
    uint32_t pc;
    uint8_t *mem;
    int halted;
    uint32_t exit_code;
    uint64_t insn_retired;
    uint64_t work_units;
    uint32_t lifts_applied;
    uint32_t lifts_refused;
    VlLiftKind last_lift_kind;
    uint8_t last_capsule[VL_RV_CAPSULE_MAX];
    uint32_t last_capsule_len;
    uint32_t last_capsule_trips;
    uint8_t last_capsule_reg_ids[4];
    uint32_t last_capsule_post_regs[4];
    uint8_t last_capsule_n_regs;
} VlRv32Vm;

int vl_rv32_load_elf(VlRv32Vm *vm, uint8_t *mem_backing, const uint8_t *elf, size_t elf_len);
int vl_rv32_run(VlRv32Vm *vm, uint64_t max_steps, int enable_lifting);
uint32_t vl_rv32_mem_fnv1a(const VlRv32Vm *vm);

#endif
