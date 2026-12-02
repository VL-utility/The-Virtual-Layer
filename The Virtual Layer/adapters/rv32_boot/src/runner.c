#include "rv32_vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <elf_path>\n", argv[0]);
        return 2;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        perror("fopen");
        return 2;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 1048576) {
        fclose(fp);
        return 2;
    }
    uint8_t *elf = (uint8_t *)malloc((size_t)sz);
    if (!elf || fread(elf, 1, (size_t)sz, fp) != (size_t)sz) {
        fclose(fp);
        free(elf);
        return 2;
    }
    fclose(fp);

    static uint8_t mem_step[VL_RV_MEM_SIZE];
    static uint8_t mem_lift[VL_RV_MEM_SIZE];
    VlRv32Vm vm_step, vm_lift;

    if (vl_rv32_load_elf(&vm_step, mem_step, elf, (size_t)sz) != 0) {
        free(elf);
        return 3;
    }
    if (vl_rv32_load_elf(&vm_lift, mem_lift, elf, (size_t)sz) != 0) {
        free(elf);
        return 3;
    }
    free(elf);

    int rc_step = vl_rv32_run(&vm_step, 50000000ull, 0);
    int rc_lift = vl_rv32_run(&vm_lift, 50000000ull, 1);
    if (rc_step != 0 || rc_lift != 0 || !vm_step.halted || !vm_lift.halted) {
        fprintf(stderr, "Execution failed: rc_step=%d rc_lift=%d\n", rc_step, rc_lift);
        return 4;
    }

    for (int i = 0; i < 32; i++) {
        if (vm_step.r[i] != vm_lift.r[i]) {
            fprintf(stderr, "Register r[%d] mismatch: step=0x%08x lift=0x%08x\n", i, vm_step.r[i], vm_lift.r[i]);
            return 5;
        }
    }
    uint32_t dg_step = vl_rv32_mem_fnv1a(&vm_step);
    uint32_t dg_lift = vl_rv32_mem_fnv1a(&vm_lift);
    if (dg_step != dg_lift || vm_step.exit_code != vm_lift.exit_code || vm_step.insn_retired != vm_lift.insn_retired) {
        fprintf(stderr, "State mismatch: dg=%08x/%08x exit=%u/%u retired=%llu/%llu\n",
                dg_step, dg_lift, vm_step.exit_code, vm_lift.exit_code,
                (unsigned long long)vm_step.insn_retired, (unsigned long long)vm_lift.insn_retired);
        return 6;
    }

    if (argc >= 4 && strcmp(argv[2], "--emit-capsule") == 0 && vm_lift.last_capsule_len > 0u) {
        FILE *cfp = fopen(argv[3], "wb");
        if (!cfp) {
            perror("fopen capsule");
            return 7;
        }
        if (fwrite(vm_lift.last_capsule, 1, vm_lift.last_capsule_len, cfp) != vm_lift.last_capsule_len) {
            fclose(cfp);
            return 7;
        }
        fclose(cfp);
    }

    printf("{\"status\":\"PASS\",\"exit_code\":%u,\"mem_fnv1a\":\"%08x\",\"insn_retired\":%llu,"
           "\"work_step\":%llu,\"work_lift\":%llu,\"lifts_applied\":%u,\"lifts_refused\":%u,"
           "\"last_lift_kind\":%d,\"last_capsule_len\":%u,\"last_capsule_trips\":%u,"
           "\"last_capsule_regs\":[",
           vm_lift.exit_code,
           dg_lift,
           (unsigned long long)vm_lift.insn_retired,
           (unsigned long long)vm_step.work_units,
           (unsigned long long)vm_lift.work_units,
           vm_lift.lifts_applied,
           vm_lift.lifts_refused,
           (int)vm_lift.last_lift_kind,
           vm_lift.last_capsule_len,
           vm_lift.last_capsule_trips);
    for (uint8_t i = 0; i < vm_lift.last_capsule_n_regs; i++) {
        uint8_t rid = vm_lift.last_capsule_reg_ids[i];
        printf("%s{\"reg\":%u,\"post_loop\":%u,\"final\":%u}", i ? "," : "", (unsigned)rid, vm_lift.last_capsule_post_regs[i], vm_lift.r[rid]);
    }
    printf("]}\n");
    return 0;
}
