#include "rv32_vm.h"

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void wr_u64(uint8_t *p, uint64_t v) {
    wr_u32(p, (uint32_t)v);
    wr_u32(p + 4, (uint32_t)(v >> 32));
}

static void vlkc_init_header(uint8_t *dst, uint8_t kind) {
    for (size_t i = 0; i < 64u; i++) dst[i] = 0u;
    dst[0] = 'V';
    dst[1] = 'L';
    dst[2] = 'K';
    dst[3] = 'C';
    dst[4] = 1u;
    dst[5] = kind;
    dst[6] = 1u; /* flags bit 0: RV32 lifted block origin */
    dst[7] = 0u;
    wr_u64(dst + 8, 0ull);  /* origin = 0 */
    wr_u64(dst + 16, 1ull); /* stride = 1 */
    wr_u64(dst + 24, 0ull); /* tick = 0 */
}

static uint32_t sign_ext(uint32_t val, unsigned bits) {
    uint32_t m = 1u << (bits - 1u);
    return (val ^ m) - m;
}

int vl_rv32_load_elf(VlRv32Vm *vm, uint8_t *mem_backing, const uint8_t *elf, size_t elf_len) {
    if (!vm || !mem_backing || !elf || elf_len < 52) return -1;
    if (rd_u32(elf) != 0x464c457fu || elf[4] != 1 || elf[5] != 1 || rd_u16(elf + 18) != 243) {
        return -1;
    }
    for (size_t i = 0; i < sizeof(*vm); i++) ((uint8_t *)vm)[i] = 0;
    for (size_t i = 0; i < VL_RV_MEM_SIZE; i++) mem_backing[i] = 0;
    vm->mem = mem_backing;

    uint32_t entry = rd_u32(elf + 24);
    uint32_t phoff = rd_u32(elf + 28);
    uint16_t phentsize = rd_u16(elf + 42);
    uint16_t phnum = rd_u16(elf + 44);
    if (phentsize < 32 || phoff > elf_len || (size_t)phnum * phentsize > elf_len - phoff) return -1;

    for (uint16_t i = 0; i < phnum; i++) {
        const uint8_t *ph = elf + phoff + (size_t)i * phentsize;
        uint32_t p_type = rd_u32(ph + 0);
        if (p_type != 1u) continue; /* PT_LOAD */
        uint32_t p_offset = rd_u32(ph + 4);
        uint32_t p_vaddr = rd_u32(ph + 8);
        uint32_t p_filesz = rd_u32(ph + 16);
        uint32_t p_memsz = rd_u32(ph + 20);
        if (p_offset > elf_len || p_filesz > elf_len - p_offset || p_filesz > p_memsz) return -1;
        if (p_vaddr >= VL_RV_MEM_SIZE || p_memsz > VL_RV_MEM_SIZE - p_vaddr) return -1;
        for (uint32_t j = 0; j < p_filesz; j++) {
            mem_backing[p_vaddr + j] = elf[p_offset + j];
        }
    }
    vm->pc = entry;
    vm->r[2] = VL_RV_MEM_SIZE - 16u; /* sp */
    return 0;
}

uint32_t vl_rv32_mem_fnv1a(const VlRv32Vm *vm) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < VL_RV_MEM_SIZE; i++) {
        h ^= vm->mem[i];
        h *= 16777619u;
    }
    return h;
}

/* =========================================================================
 * Basic-Block Ground Lifter (Strictly separates pure Z/2^32Z from pure F_2!)
 * Recognizes backward countdown loops:
 *   loop_pc:
 *     <body_0 ... body_{L-1}>
 *     addi r_cnt, r_cnt, -1
 *     bne  r_cnt, x0, loop_pc
 * ========================================================================= */

#define MAX_TRACKED 4

static int find_reg_slot(int *slots, int *n_slots, int reg) {
    if (reg == 0) return -1;
    for (int i = 0; i < *n_slots; i++) {
        if (slots[i] == reg) return i;
    }
    if (*n_slots >= MAX_TRACKED) return -2;
    int idx = *n_slots;
    slots[idx] = reg;
    (*n_slots)++;
    return idx;
}

static void mat5_mul_mod32(uint32_t out[5][5], const uint32_t a[5][5], const uint32_t b[5][5]) {
    uint32_t tmp[5][5];
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            uint32_t acc = 0;
            for (int k = 0; k < 5; k++) {
                acc += a[i][k] * b[k][j];
            }
            tmp[i][j] = acc;
        }
    }
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) out[i][j] = tmp[i][j];
}

/* 128x128 GF(2) affine composition: y = A * x ^ b where (col_lo[j], col_hi[j]) is 128-bit output column for bit j */
static void gf2_128_apply(
    uint64_t *out_lo, uint64_t *out_hi,
    const uint64_t col_lo[128], const uint64_t col_hi[128],
    uint64_t b_lo, uint64_t b_hi,
    uint64_t x_lo, uint64_t x_hi,
    unsigned total_bits
) {
    uint64_t r_lo = b_lo;
    uint64_t r_hi = b_hi;
    for (unsigned j = 0; j < total_bits; j++) {
        uint64_t bit = (j < 64u) ? ((x_lo >> j) & 1ull) : ((x_hi >> (j - 64u)) & 1ull);
        if (bit) {
            r_lo ^= col_lo[j];
            r_hi ^= col_hi[j];
        }
    }
    *out_lo = r_lo;
    *out_hi = r_hi;
}

static void gf2_128_compose(
    uint64_t out_lo[128], uint64_t out_hi[128], uint64_t *out_b_lo, uint64_t *out_b_hi,
    const uint64_t a2_lo[128], const uint64_t a2_hi[128], uint64_t b2_lo, uint64_t b2_hi,
    const uint64_t a1_lo[128], const uint64_t a1_hi[128], uint64_t b1_lo, uint64_t b1_hi,
    unsigned total_bits
) {
    uint64_t next_lo[128];
    uint64_t next_hi[128];
    for (unsigned k = 0; k < total_bits; k++) {
        gf2_128_apply(&next_lo[k], &next_hi[k], a2_lo, a2_hi, 0ull, 0ull, a1_lo[k], a1_hi[k], total_bits);
    }
    uint64_t nb_lo = 0ull, nb_hi = 0ull;
    gf2_128_apply(&nb_lo, &nb_hi, a2_lo, a2_hi, b2_lo, b2_hi, b1_lo, b1_hi, total_bits);
    for (unsigned k = 0; k < total_bits; k++) {
        out_lo[k] = next_lo[k];
        out_hi[k] = next_hi[k];
    }
    *out_b_lo = nb_lo;
    *out_b_hi = nb_hi;
}

static void eval_f2_body_regs(
    const VlRv32Vm *vm,
    uint32_t loop_pc,
    uint32_t branch_pc,
    const int slots[MAX_TRACKED],
    int n_slots,
    uint32_t rv[MAX_TRACKED]
) {
    for (uint32_t p = loop_pc; p < branch_pc - 4u; p += 4u) {
        uint32_t ins = rd_u32(vm->mem + p);
        uint32_t op = ins & 0x7fu;
        int rd = (int)((ins >> 7) & 31u);
        if (rd == 0) continue;
        int d_idx = -1;
        for (int i = 0; i < n_slots; i++) if (slots[i] == rd) { d_idx = i; break; }
        if (d_idx < 0) continue;
        uint32_t f3 = (ins >> 12) & 7u;
        int rs1 = (int)((ins >> 15) & 31u);
        uint32_t v1 = 0u;
        if (rs1 != 0) {
            for (int i = 0; i < n_slots; i++) if (slots[i] == rs1) { v1 = rv[i]; break; }
        }
        if (op == 0x37u) {
            rv[d_idx] = ins & 0xfffff000u;
        } else if (op == 0x13u) {
            uint32_t imm = sign_ext(ins >> 20, 12);
            unsigned sh = imm & 31u;
            if (f3 == 4u) rv[d_idx] = v1 ^ imm;
            else if (f3 == 6u) rv[d_idx] = v1 | imm;
            else if (f3 == 7u) rv[d_idx] = v1 & imm;
            else if (f3 == 1u) rv[d_idx] = v1 << sh;
            else if (f3 == 5u) {
                if ((ins >> 30) & 1u) {
                    rv[d_idx] = sh ? ((v1 >> sh) | ((v1 & 0x80000000u) ? (~0u << (32u - sh)) : 0u)) : v1;
                } else {
                    rv[d_idx] = v1 >> sh;
                }
            }
        } else if (op == 0x33u && f3 == 4u) {
            int rs2 = (int)((ins >> 20) & 31u);
            uint32_t v2 = 0u;
            if (rs2 != 0) {
                for (int i = 0; i < n_slots; i++) if (slots[i] == rs2) { v2 = rv[i]; break; }
            }
            rv[d_idx] = v1 ^ v2;
        }
    }
}

static void pack_slots_128(const uint32_t rv[MAX_TRACKED], int n_slots, uint64_t *lo, uint64_t *hi) {
    uint64_t l = 0ull, h = 0ull;
    if (n_slots > 0) l |= (uint64_t)rv[0];
    if (n_slots > 1) l |= ((uint64_t)rv[1]) << 32;
    if (n_slots > 2) h |= (uint64_t)rv[2];
    if (n_slots > 3) h |= ((uint64_t)rv[3]) << 32;
    *lo = l;
    *hi = h;
}

static int try_lift_countdown_loop(VlRv32Vm *vm, uint32_t loop_pc) {
    /* Scan forward up to 24 instructions to find `addi r_cnt, r_cnt, -1; bne r_cnt, x0, loop_pc` */
    uint32_t branch_pc = 0;
    uint32_t cnt_reg = 0;
    int found = 0;

    for (uint32_t scan = loop_pc + 4u; scan <= loop_pc + 96u && scan + 8u <= VL_RV_MEM_SIZE; scan += 4u) {
        uint32_t ins_addi = rd_u32(vm->mem + scan);
        uint32_t ins_bne = rd_u32(vm->mem + scan + 4u);
        /* Match ADDI rd, rs1, -1: opcode=0x13, funct3=0, imm=0xfff */
        if ((ins_addi & 0xfff0707fu) == 0xfff00013u) {
            uint32_t rd = (ins_addi >> 7) & 31u;
            uint32_t rs1 = (ins_addi >> 15) & 31u;
            if (rd != 0 && rd == rs1) {
                /* Check BNE rd, x0, offset (opcode=0x63, funct3=1, rs1=rd, rs2=0) */
                if ((ins_bne & 0x01f0707fu) == 0x00001063u && (((ins_bne >> 15) & 31u) == rd)) {
                    uint32_t b_imm = (((ins_bne >> 31) & 1u) << 12)
                                   | (((ins_bne >> 7) & 1u) << 11)
                                   | (((ins_bne >> 25) & 63u) << 5)
                                   | (((ins_bne >> 8) & 15u) << 1);
                    uint32_t target = (scan + 4u) + sign_ext(b_imm, 13);
                    if (target == loop_pc) {
                        branch_pc = scan + 4u;
                        cnt_reg = rd;
                        found = 1;
                        break;
                    }
                }
            }
        }
    }
    if (!found) return 0;

    uint32_t trips = vm->r[cnt_reg];
    uint32_t body_len = (branch_pc - 4u - loop_pc) / 4u;
    if (body_len == 0 || trips < 32u) return 0; /* Only lift above crossover threshold */

    int has_z2_32 = 0;
    int has_f2 = 0;
    int slots[MAX_TRACKED] = {0, 0, 0, 0};
    int n_slots = 0;

    /* Inspect body instructions strictly for ring purity and absence of cnt_reg interference */
    for (uint32_t p = loop_pc; p < branch_pc - 4u; p += 4u) {
        uint32_t ins = rd_u32(vm->mem + p);
        uint32_t op = ins & 0x7fu;
        uint32_t rd = (ins >> 7) & 31u;
        uint32_t f3 = (ins >> 12) & 7u;
        uint32_t rs1 = (ins >> 15) & 31u;
        uint32_t rs2 = (ins >> 20) & 31u;
        uint32_t f7 = ins >> 25;

        if (op == 0x03u || op == 0x23u || op == 0x73u || op == 0x63u || op == 0x6fu || op == 0x67u) {
            vm->lifts_refused++;
            vm->last_lift_kind = VL_LIFT_REFUSED_MEMORY_OR_SYS;
            return 0;
        }
        if (rd == cnt_reg || rs1 == cnt_reg || (op == 0x33u && rs2 == cnt_reg)) {
            vm->lifts_refused++;
            vm->last_lift_kind = VL_LIFT_REFUSED_NONAFFINE;
            return 0;
        }
        if (op == 0x33u && f7 == 0x01u) { /* RV32M MUL/DIV/REM */
            vm->lifts_refused++;
            vm->last_lift_kind = VL_LIFT_REFUSED_NONAFFINE;
            return 0;
        }
        if (op == 0x13u) {
            if (f3 == 0u) has_z2_32 = 1; /* ADDI */
            else if (f3 == 4u || f3 == 6u || f3 == 7u || f3 == 5u) has_f2 = 1; /* XORI/ORI/ANDI/SRLI/SRAI */
            else if (f3 == 1u) { /* SLLI is BOTH x * 2^k mod 2^32 AND F_2 bit-shift! */ }
            else { vm->lifts_refused++; vm->last_lift_kind = VL_LIFT_REFUSED_NONAFFINE; return 0; }
            if (rd != 0 && find_reg_slot(slots, &n_slots, (int)rd) < 0) { vm->lifts_refused++; return 0; }
            if (rs1 != 0 && find_reg_slot(slots, &n_slots, (int)rs1) < 0) { vm->lifts_refused++; return 0; }
        } else if (op == 0x33u) {
            if (f3 == 0u && (f7 == 0x00u || f7 == 0x20u)) has_z2_32 = 1; /* ADD / SUB */
            else if (f3 == 4u && f7 == 0x00u) has_f2 = 1; /* XOR */
            else { vm->lifts_refused++; vm->last_lift_kind = VL_LIFT_REFUSED_NONAFFINE; return 0; }
            if (rd != 0 && find_reg_slot(slots, &n_slots, (int)rd) < 0) { vm->lifts_refused++; return 0; }
            if (rs1 != 0 && find_reg_slot(slots, &n_slots, (int)rs1) < 0) { vm->lifts_refused++; return 0; }
            if (rs2 != 0 && find_reg_slot(slots, &n_slots, (int)rs2) < 0) { vm->lifts_refused++; return 0; }
        } else if (op == 0x37u) { /* LUI */
            if (rd != 0 && find_reg_slot(slots, &n_slots, (int)rd) < 0) { vm->lifts_refused++; return 0; }
        } else {
            vm->lifts_refused++;
            vm->last_lift_kind = VL_LIFT_REFUSED_NONAFFINE;
            return 0;
        }
    }

    /* Stage-2 Mitigation: STRICTLY refuse mixed Z/2^32Z + F_2 loops! */
    if (has_z2_32 && has_f2) {
        vm->lifts_refused++;
        vm->last_lift_kind = VL_LIFT_REFUSED_MIXED_RING;
        return 0;
    }

    if (!has_f2) {
        /* Pure Z/2^32Z Homogeneous 5x5 Affine Block Lift (VL-K K1) */
        uint32_t M[5][5] = {{0}};
        for (int i = 0; i < 5; i++) M[i][i] = 1u;

        for (uint32_t p = loop_pc; p < branch_pc - 4u; p += 4u) {
            uint32_t ins = rd_u32(vm->mem + p);
            uint32_t op = ins & 0x7fu;
            int rd = (int)((ins >> 7) & 31u);
            if (rd == 0) continue;
            int d_idx = find_reg_slot(slots, &n_slots, rd);
            uint32_t f3 = (ins >> 12) & 7u;
            int rs1 = (int)((ins >> 15) & 31u);
            int s1_idx = rs1 == 0 ? -1 : find_reg_slot(slots, &n_slots, rs1);

            uint32_t new_row[5] = {0, 0, 0, 0, 0};
            if (op == 0x37u) {
                new_row[4] = ins & 0xfffff000u;
            } else if (op == 0x13u && f3 == 0u) {
                uint32_t imm = sign_ext(ins >> 20, 12);
                if (s1_idx >= 0) for (int k = 0; k < 5; k++) new_row[k] = M[s1_idx][k];
                new_row[4] += imm;
            } else if (op == 0x13u && f3 == 1u) {
                unsigned sh = (ins >> 20) & 31u;
                if (s1_idx >= 0) for (int k = 0; k < 5; k++) new_row[k] = M[s1_idx][k] << sh;
            } else if (op == 0x33u && f3 == 0u) {
                int rs2 = (int)((ins >> 20) & 31u);
                int s2_idx = rs2 == 0 ? -1 : find_reg_slot(slots, &n_slots, rs2);
                uint32_t sub = (ins >> 30) & 1u;
                for (int k = 0; k < 5; k++) {
                    uint32_t a = s1_idx >= 0 ? M[s1_idx][k] : 0u;
                    uint32_t b = s2_idx >= 0 ? M[s2_idx][k] : 0u;
                    new_row[k] = sub ? (a - b) : (a + b);
                }
            }
            for (int k = 0; k < 5; k++) M[d_idx][k] = new_row[k];
        }

        /* Export pre-jump VLKC v1 Kind-3 (affine_z32) portable key-state capsule */
        {
            uint32_t dim = (uint32_t)(n_slots + 1);
            uint32_t cap_len = 68u + 4u * dim + 4u * dim * dim;
            if (cap_len <= VL_RV_CAPSULE_MAX) {
                vlkc_init_header(vm->last_capsule, 3u);
                vm->last_capsule[64] = (uint8_t)dim;
                vm->last_capsule[65] = 0u;
                vm->last_capsule[66] = 0u;
                vm->last_capsule[67] = 0u;
                for (int i = 0; i < n_slots; i++) {
                    wr_u32(vm->last_capsule + 68u + 4u * (uint32_t)i, vm->r[slots[i]]);
                    vm->last_capsule_reg_ids[i] = (uint8_t)slots[i];
                }
                wr_u32(vm->last_capsule + 68u + 4u * (uint32_t)n_slots, 1u);
                uint32_t m_off = 68u + 4u * dim;
                for (uint32_t i = 0; i < dim; i++) {
                    for (uint32_t j = 0; j < dim; j++) {
                        uint32_t mv = 0u;
                        if (i < (uint32_t)n_slots && j < (uint32_t)n_slots) {
                            mv = M[i][j];
                        } else if (i < (uint32_t)n_slots && j == (uint32_t)n_slots) {
                            mv = M[i][4];
                        } else if (i == (uint32_t)n_slots && j == (uint32_t)n_slots) {
                            mv = 1u;
                        }
                        wr_u32(vm->last_capsule + m_off + 4u * (i * dim + j), mv);
                    }
                }
                vm->last_capsule_len = cap_len;
                vm->last_capsule_trips = trips;
                vm->last_capsule_n_regs = (uint8_t)n_slots;
            }
        }

        uint32_t P[5][5] = {{0}};
        for (int i = 0; i < 5; i++) P[i][i] = 1u;
        uint32_t base[5][5];
        for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) base[i][j] = M[i][j];

        uint32_t n = trips;
        uint64_t work = 5ull * body_len;
        while (n > 0) {
            if (n & 1u) {
                mat5_mul_mod32(P, base, P);
                work += 25ull;
            }
            n >>= 1;
            if (n > 0) {
                mat5_mul_mod32(base, base, base);
                work += 125ull;
            }
        }

        uint32_t vec_in[5] = {0, 0, 0, 0, 1u};
        for (int i = 0; i < n_slots; i++) vec_in[i] = vm->r[slots[i]];
        for (int i = 0; i < n_slots; i++) {
            uint32_t acc = 0;
            for (int k = 0; k < 5; k++) acc += P[i][k] * vec_in[k];
            vm->r[slots[i]] = acc;
            vm->last_capsule_post_regs[i] = acc;
        }
        vm->r[cnt_reg] = 0u;
        vm->pc = branch_pc + 4u;
        vm->insn_retired += (uint64_t)trips * (body_len + 2u);
        vm->work_units += work;
        vm->lifts_applied++;
        vm->last_lift_kind = VL_LIFT_Z2_32_AFFINE;
        return 1;
    }

    /* Pure F_2^{32 * n_slots} Linear/Affine Lift (0..4 registers, up to 128 bits!) */
    if (n_slots == 0) {
        vm->r[cnt_reg] = 0u;
        vm->pc = branch_pc + 4u;
        vm->insn_retired += (uint64_t)trips * (body_len + 2u);
        vm->work_units += body_len;
        vm->lifts_applied++;
        vm->last_lift_kind = VL_LIFT_F2_LINEAR;
        return 1;
    }

    {
        unsigned total_bits = (unsigned)(32 * n_slots);
        uint64_t col_lo[128];
        uint64_t col_hi[128];
        uint32_t rv_zero[MAX_TRACKED];
        for (int i = 0; i < MAX_TRACKED; i++) rv_zero[i] = 0u;
        eval_f2_body_regs(vm, loop_pc, branch_pc, slots, n_slots, rv_zero);
        uint64_t b_lo = 0ull, b_hi = 0ull;
        pack_slots_128(rv_zero, n_slots, &b_lo, &b_hi);

        /* Exact symbolic differentiation over F_2: A e_j = f(e_j) ^ f(0) */
        for (unsigned j = 0; j < total_bits; j++) {
            uint32_t rv_ej[MAX_TRACKED];
            for (int i = 0; i < MAX_TRACKED; i++) rv_ej[i] = 0u;
            rv_ej[j >> 5] = 1u << (j & 31u);
            eval_f2_body_regs(vm, loop_pc, branch_pc, slots, n_slots, rv_ej);
            uint64_t ej_lo = 0ull, ej_hi = 0ull;
            pack_slots_128(rv_ej, n_slots, &ej_lo, &ej_hi);
            col_lo[j] = ej_lo ^ b_lo;
            col_hi[j] = ej_hi ^ b_hi;
        }

        /* Export pre-jump VLKC v1 Kind-4 (gf2_affine) portable key-state capsule */
        {
            uint32_t n_words = (total_bits <= 64u) ? 1u : 2u;
            uint32_t w_pad = 64u * n_words;
            uint32_t mat_u64s = w_pad * n_words;
            uint32_t cap_len = 68u + 16u * n_words + 8u * mat_u64s;
            if (cap_len <= VL_RV_CAPSULE_MAX) {
                uint32_t rv_pre[MAX_TRACKED] = {0, 0, 0, 0};
                for (int i = 0; i < n_slots; i++) {
                    rv_pre[i] = vm->r[slots[i]];
                    vm->last_capsule_reg_ids[i] = (uint8_t)slots[i];
                }
                uint64_t x0_lo_p = 0ull, x0_hi_p = 0ull;
                pack_slots_128(rv_pre, n_slots, &x0_lo_p, &x0_hi_p);

                vlkc_init_header(vm->last_capsule, 4u);
                vm->last_capsule[64] = (uint8_t)n_words;
                vm->last_capsule[65] = 0u;
                vm->last_capsule[66] = 0u;
                vm->last_capsule[67] = 0u;
                wr_u64(vm->last_capsule + 68u, x0_lo_p);
                if (n_words == 2u) wr_u64(vm->last_capsule + 76u, x0_hi_p);
                uint32_t b_off = 68u + 8u * n_words;
                wr_u64(vm->last_capsule + b_off, b_lo);
                if (n_words == 2u) wr_u64(vm->last_capsule + b_off + 8u, b_hi);
                uint32_t a_off = 68u + 16u * n_words;
                for (uint32_t j = 0; j < w_pad; j++) {
                    uint64_t c0 = (j < total_bits) ? col_lo[j] : 0ull;
                    uint64_t c1 = (j < total_bits) ? col_hi[j] : 0ull;
                    wr_u64(vm->last_capsule + a_off + 8u * (j * n_words), c0);
                    if (n_words == 2u) {
                        wr_u64(vm->last_capsule + a_off + 8u * (j * n_words + 1u), c1);
                    }
                }
                vm->last_capsule_len = cap_len;
                vm->last_capsule_trips = trips;
                vm->last_capsule_n_regs = (uint8_t)n_slots;
            }
        }

        uint64_t acc_lo[128];
        uint64_t acc_hi[128];
        for (unsigned j = 0; j < total_bits; j++) {
            if (j < 64u) {
                acc_lo[j] = 1ull << j;
                acc_hi[j] = 0ull;
            } else {
                acc_lo[j] = 0ull;
                acc_hi[j] = 1ull << (j - 64u);
            }
        }
        uint64_t acc_b_lo = 0ull, acc_b_hi = 0ull;

        uint32_t n = trips;
        uint64_t work = (uint64_t)(total_bits + 1u) * body_len;
        while (n > 0) {
            if (n & 1u) {
                gf2_128_compose(
                    acc_lo, acc_hi, &acc_b_lo, &acc_b_hi,
                    col_lo, col_hi, b_lo, b_hi,
                    acc_lo, acc_hi, acc_b_lo, acc_b_hi,
                    total_bits
                );
                work += total_bits;
            }
            n >>= 1;
            if (n > 0) {
                gf2_128_compose(
                    col_lo, col_hi, &b_lo, &b_hi,
                    col_lo, col_hi, b_lo, b_hi,
                    col_lo, col_hi, b_lo, b_hi,
                    total_bits
                );
                work += total_bits;
            }
        }

        uint32_t rv_in[MAX_TRACKED] = {0, 0, 0, 0};
        for (int i = 0; i < n_slots; i++) rv_in[i] = vm->r[slots[i]];
        uint64_t x0_lo = 0ull, x0_hi = 0ull, xt_lo = 0ull, xt_hi = 0ull;
        pack_slots_128(rv_in, n_slots, &x0_lo, &x0_hi);
        gf2_128_apply(&xt_lo, &xt_hi, acc_lo, acc_hi, acc_b_lo, acc_b_hi, x0_lo, x0_hi, total_bits);

        if (n_slots > 0) { vm->r[slots[0]] = (uint32_t)xt_lo; vm->last_capsule_post_regs[0] = (uint32_t)xt_lo; }
        if (n_slots > 1) { vm->r[slots[1]] = (uint32_t)(xt_lo >> 32); vm->last_capsule_post_regs[1] = (uint32_t)(xt_lo >> 32); }
        if (n_slots > 2) { vm->r[slots[2]] = (uint32_t)xt_hi; vm->last_capsule_post_regs[2] = (uint32_t)xt_hi; }
        if (n_slots > 3) { vm->r[slots[3]] = (uint32_t)(xt_hi >> 32); vm->last_capsule_post_regs[3] = (uint32_t)(xt_hi >> 32); }
        vm->r[cnt_reg] = 0u;
        vm->pc = branch_pc + 4u;
        vm->insn_retired += (uint64_t)trips * (body_len + 2u);
        vm->work_units += work;
        vm->lifts_applied++;
        vm->last_lift_kind = VL_LIFT_F2_LINEAR;
        return 1;
    }
}

int vl_rv32_run(VlRv32Vm *vm, uint64_t max_steps, int enable_lifting) {
    uint64_t steps = 0;
    uint32_t last_attempted_loop = ~0u;

    while (!vm->halted) {
        if (steps >= max_steps) return -2;
        if ((vm->pc & 3u) || vm->pc + 4u > VL_RV_MEM_SIZE) return -3;

        if (enable_lifting && vm->pc != last_attempted_loop) {
            if (try_lift_countdown_loop(vm, vm->pc)) {
                last_attempted_loop = ~0u;
                continue;
            }
            last_attempted_loop = vm->pc;
        }

        uint32_t ins = rd_u32(vm->mem + vm->pc);
        uint32_t op = ins & 0x7fu;
        uint32_t rd = (ins >> 7) & 31u;
        uint32_t f3 = (ins >> 12) & 7u;
        uint32_t rs1 = (ins >> 15) & 31u;
        uint32_t rs2 = (ins >> 20) & 31u;
        uint32_t f7 = ins >> 25;
        uint32_t v1 = vm->r[rs1];
        uint32_t v2 = vm->r[rs2];
        uint32_t next_pc = vm->pc + 4u;
        uint32_t wb = 0u;
        int do_wb = 0;

        steps++;
        vm->insn_retired++;
        vm->work_units++;

        switch (op) {
            case 0x37u: /* LUI */
                wb = ins & 0xfffff000u; do_wb = 1; break;
            case 0x17u: /* AUIPC */
                wb = vm->pc + (ins & 0xfffff000u); do_wb = 1; break;
            case 0x6fu: { /* JAL */
                uint32_t imm = (((ins >> 31) & 1u) << 20)
                             | (((ins >> 12) & 0xffu) << 12)
                             | (((ins >> 20) & 1u) << 11)
                             | (((ins >> 21) & 0x3ffu) << 1);
                wb = next_pc; do_wb = 1;
                next_pc = vm->pc + sign_ext(imm, 21);
                last_attempted_loop = ~0u;
                break;
            }
            case 0x67u: { /* JALR */
                uint32_t imm = sign_ext(ins >> 20, 12);
                wb = next_pc; do_wb = 1;
                next_pc = (v1 + imm) & ~1u;
                last_attempted_loop = ~0u;
                break;
            }
            case 0x63u: { /* BRANCH */
                uint32_t imm = (((ins >> 31) & 1u) << 12)
                             | (((ins >> 7) & 1u) << 11)
                             | (((ins >> 25) & 63u) << 5)
                             | (((ins >> 8) & 15u) << 1);
                int take = 0;
                if (f3 == 0u) take = (v1 == v2);
                else if (f3 == 1u) take = (v1 != v2);
                else if (f3 == 4u) take = ((int32_t)v1 < (int32_t)v2);
                else if (f3 == 5u) take = ((int32_t)v1 >= (int32_t)v2);
                else if (f3 == 6u) take = (v1 < v2);
                else if (f3 == 7u) take = (v1 >= v2);
                else return -4;
                if (take) {
                    next_pc = vm->pc + sign_ext(imm, 13);
                }
                break;
            }
            case 0x03u: { /* LOAD */
                uint32_t addr = v1 + sign_ext(ins >> 20, 12);
                if (f3 == 2u) {
                    if (addr + 4u > VL_RV_MEM_SIZE) return -5;
                    wb = rd_u32(vm->mem + addr);
                } else if (f3 == 1u) {
                    if (addr + 2u > VL_RV_MEM_SIZE) return -5;
                    wb = sign_ext(rd_u16(vm->mem + addr), 16);
                } else if (f3 == 5u) {
                    if (addr + 2u > VL_RV_MEM_SIZE) return -5;
                    wb = rd_u16(vm->mem + addr);
                } else if (f3 == 4u) {
                    if (addr + 1u > VL_RV_MEM_SIZE) return -5;
                    wb = vm->mem[addr];
                } else if (f3 == 0u) {
                    if (addr + 1u > VL_RV_MEM_SIZE) return -5;
                    wb = sign_ext(vm->mem[addr], 8);
                } else return -4;
                do_wb = 1;
                break;
            }
            case 0x23u: { /* STORE */
                uint32_t imm = ((ins >> 25) << 5) | ((ins >> 7) & 31u);
                uint32_t addr = v1 + sign_ext(imm, 12);
                if (f3 == 2u) {
                    if (addr + 4u > VL_RV_MEM_SIZE) return -5;
                    wr_u32(vm->mem + addr, v2);
                } else if (f3 == 1u) {
                    if (addr + 2u > VL_RV_MEM_SIZE) return -5;
                    vm->mem[addr] = (uint8_t)v2;
                    vm->mem[addr + 1u] = (uint8_t)(v2 >> 8);
                } else if (f3 == 0u) {
                    if (addr + 1u > VL_RV_MEM_SIZE) return -5;
                    vm->mem[addr] = (uint8_t)v2;
                } else return -4;
                break;
            }
            case 0x13u: { /* OP-IMM */
                uint32_t imm = sign_ext(ins >> 20, 12);
                unsigned sh = imm & 31u;
                if (f3 == 0u) wb = v1 + imm;
                else if (f3 == 2u) wb = ((int32_t)v1 < (int32_t)imm) ? 1u : 0u;
                else if (f3 == 3u) wb = (v1 < imm) ? 1u : 0u;
                else if (f3 == 4u) wb = v1 ^ imm;
                else if (f3 == 6u) wb = v1 | imm;
                else if (f3 == 7u) wb = v1 & imm;
                else if (f3 == 1u) wb = v1 << sh;
                else if (f3 == 5u) {
                    if ((ins >> 30) & 1u) wb = (uint32_t)((int32_t)v1 >> sh);
                    else wb = v1 >> sh;
                }
                do_wb = 1;
                break;
            }
            case 0x33u: { /* OP / RV32M */
                if (f7 == 0x01u) {
                    if (f3 == 0u) wb = v1 * v2;
                    else if (f3 == 1u) wb = (uint32_t)(((int64_t)(int32_t)v1 * (int64_t)(int32_t)v2) >> 32);
                    else if (f3 == 2u) wb = (uint32_t)(((int64_t)(int32_t)v1 * (int64_t)(uint64_t)v2) >> 32);
                    else if (f3 == 3u) wb = (uint32_t)(((uint64_t)v1 * (uint64_t)v2) >> 32);
                    else if (f3 == 4u) wb = (v2 == 0u) ? ~0u : ((v1 == 0x80000000u && v2 == ~0u) ? v1 : (uint32_t)((int32_t)v1 / (int32_t)v2));
                    else if (f3 == 5u) wb = (v2 == 0u) ? ~0u : (v1 / v2);
                    else if (f3 == 6u) wb = (v2 == 0u) ? v1 : ((v1 == 0x80000000u && v2 == ~0u) ? 0u : (uint32_t)((int32_t)v1 % (int32_t)v2));
                    else if (f3 == 7u) wb = (v2 == 0u) ? v1 : (v1 % v2);
                    else return -4;
                } else {
                    unsigned sh = v2 & 31u;
                    if (f3 == 0u) wb = (f7 == 0x20u) ? (v1 - v2) : (v1 + v2);
                    else if (f3 == 1u) wb = v1 << sh;
                    else if (f3 == 2u) wb = ((int32_t)v1 < (int32_t)v2) ? 1u : 0u;
                    else if (f3 == 3u) wb = (v1 < v2) ? 1u : 0u;
                    else if (f3 == 4u) wb = v1 ^ v2;
                    else if (f3 == 5u) wb = (f7 == 0x20u) ? (uint32_t)((int32_t)v1 >> sh) : (v1 >> sh);
                    else if (f3 == 6u) wb = v1 | v2;
                    else if (f3 == 7u) wb = v1 & v2;
                    else return -4;
                }
                do_wb = 1;
                break;
            }
            case 0x73u: { /* ECALL */
                if (vm->r[17] == 93u || vm->r[17] == 94u) {
                    vm->halted = 1;
                    vm->exit_code = vm->r[10];
                    return 0;
                }
                return -6;
            }
            default:
                return -4;
        }
        if (do_wb && rd != 0u) vm->r[rd] = wb;
        vm->r[0] = 0u;
        vm->pc = next_pc;
    }
    return 0;
}
