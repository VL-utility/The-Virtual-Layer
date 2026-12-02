r"""Conventional Machine, RV32IM Basic-Block Ground Lifter, `SparseClock`, `ROPool`,
and `vl-machine` Word32 Demand/Affine-Jump Engine (`adapters/rv32_boot`).

Enforces Stage-2 algebraic separation:
- Pure $\mathbb{Z}/2^{32}\mathbb{Z}$ affine loops (`ADDI`, `ADD`, `SUB`, `SLLI`, `LUI`) -> $5 \times 5$ homogeneous K1 matrix $M^n \pmod{2^{32}}$
- Pure $\mathbb{F}_2^{32}$ bit-linear loops (`XOR`, `XORI`, `ANDI`, `ORI`, `SLLI`, `SRLI`, `SRAI`) -> `vl-core` Four-Russians `gf2_affine_pow_u64`
- Mixed $\mathbb{Z}/2^{32}\mathbb{Z}$ + $\mathbb{F}_2$ or dynamic `MULR` or memory `LW`/`SW` -> Explicitly refused (`REFUSED_MIXED_RING` / `REFUSED_NONAFFINE`),
  executing via step-by-step RV32IM interpreter with zero semantic divergence!
"""

from __future__ import annotations

from array import array
import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import struct

from vl.accel import BRIDGE
from vl.canonical import sha256_hex
from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule

MASK32: int = 0xFFFF_FFFF
RV_MEM_SIZE: int = 64 * 1024


# ============================================================================
# 1. Minimal RV32IM Assembler & ELF32 Builder (for Cross-Platform ELF Tests)
# ============================================================================

def rv_enc_r(opcode: int, rd: int, funct3: int, rs1: int, rs2: int, funct7: int) -> int:
    return ((funct7 & 0x7F) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | ((rd & 31) << 7) | (opcode & 0x7F)


def rv_enc_i(opcode: int, rd: int, funct3: int, rs1: int, imm12: int) -> int:
    if not (-2048 <= imm12 <= 2047):
        raise ValueError(f"RV32I 12-bit signed immediate {imm12} outside [-2048, 2047] (use LUI + ADDI for larger constants).")
    return ((imm12 & 0xFFF) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | ((rd & 31) << 7) | (opcode & 0x7F)


def rv_enc_s(opcode: int, funct3: int, rs1: int, rs2: int, imm12: int) -> int:
    imm = imm12 & 0xFFF
    return ((imm >> 5) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | ((imm & 31) << 7) | (opcode & 0x7F)


def rv_enc_b(opcode: int, funct3: int, rs1: int, rs2: int, offset: int) -> int:
    imm = offset & 0x1FFF
    b12 = (imm >> 12) & 1
    b11 = (imm >> 11) & 1
    b10_5 = (imm >> 5) & 0x3F
    b4_1 = (imm >> 1) & 0x0F
    return (b12 << 31) | (b10_5 << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | (b4_1 << 8) | (b11 << 7) | (opcode & 0x7F)


def rv_enc_u(opcode: int, rd: int, imm20_shifted: int) -> int:
    return (imm20_shifted & 0xFFFFF000) | ((rd & 31) << 7) | (opcode & 0x7F)


def build_rv32_elf(insns: Sequence[int], *, entry_vaddr: int = 0x1000) -> bytes:
    """Pack raw 32-bit RV32IM machine instructions into a valid freestanding ELF32 (`EM_RISCV = 243`) image."""
    code = b"".join(struct.pack("<I", w & MASK32) for w in insns)
    ehdr_size = 52
    phdr_size = 32
    file_off = 0x100  # page/paragraph aligned
    pad = b"\x00" * (file_off - (ehdr_size + phdr_size))

    e_ident = b"\x7fELF" + bytes([1, 1, 1]) + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        e_ident,
        2,              # ET_EXEC
        243,            # EM_RISCV
        1,              # EV_CURRENT
        entry_vaddr,
        ehdr_size,      # e_phoff
        0,              # e_shoff
        0,              # e_flags
        ehdr_size,
        phdr_size,
        1,              # e_phnum
        0, 0, 0,
    )
    phdr = struct.pack(
        "<IIIIIIII",
        1,              # PT_LOAD
        file_off,
        entry_vaddr,
        entry_vaddr,
        len(code),
        len(code),
        5,              # PF_R | PF_X
        0x1000,
    )
    return ehdr + phdr + pad + code


# ============================================================================
# 2. Cross-Platform RV32IM Interpreter + Basic-Block Ground Lifter (`vl-core` Backed)
# ============================================================================

def _sxt(val: int, bits: int) -> int:
    m = 1 << (bits - 1)
    return ((val & ((1 << bits) - 1)) ^ m) - m


def _mat_mul_mod32(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    out = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik:
                for j in range(n):
                    out[i][j] = (out[i][j] + aik * b[k][j]) & MASK32
    return out


def w_ground_k1_cost(trips: int, body_len: int) -> int:
    r"""`VL-K` K1 Ground cost equation: $W_{\text{ground}}(n, L) = 5L + 25\mathrm{popcount}(n) + 125\lfloor \log_2 n \rfloor$."""
    if trips <= 0:
        return 0
    return 5 * body_len + 25 * trips.bit_count() + 125 * (trips.bit_length() - 1)


@dataclass(frozen=True)
class Rv32RunReport:
    registers: tuple[int, ...]
    mem_sha256: str
    exit_code: int
    insn_retired: int
    work_units: int
    lifts_applied: int
    lifts_refused: int
    last_lift_status: str


class Rv32Machine:
    """Deterministic RV32IM ELF VM with optional basic-block Ground lifting to `vl-core`."""

    def __init__(self, elf_bytes: bytes, *, mem_size: int = RV_MEM_SIZE) -> None:
        if len(elf_bytes) < 52 or elf_bytes[:4] != b"\x7fELF":
            raise ValueError("Invalid ELF32 header.")
        _, e_type, e_machine, _, e_entry, e_phoff, _, _, _, e_phentsize, e_phnum, _, _, _ = struct.unpack(
            "<16sHHIIIIIHHHHHH", elf_bytes[:52]
        )
        if e_type != 2 or e_machine != 243:
            raise ValueError("Expected RV32 ET_EXEC ELF.")
        self.mem_size = mem_size
        self.mem = bytearray(mem_size)
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            p_type, p_offset, p_vaddr, _, p_filesz, p_memsz, _, _ = struct.unpack("<IIIIIIII", elf_bytes[off:off + 32])
            if p_type != 1:
                continue
            if p_vaddr + p_memsz > mem_size:
                raise ValueError("PT_LOAD exceeds VM RAM.")
            self.mem[p_vaddr:p_vaddr + p_filesz] = elf_bytes[p_offset:p_offset + p_filesz]
        self.r = [0] * 32
        self.r[2] = mem_size - 16
        self.pc = e_entry

    def _try_lift_loop(
        self,
        loop_pc: int,
        *,
        capsule_interpreter: str = "auto",
        collect_capsules: list[dict[str, object]] | None = None,
    ) -> tuple[bool, str, int, int]:
        """Inspect backward countdown loop at `loop_pc`. Returns `(lifted, status, retired_delta, work_delta)`."""
        branch_pc = -1
        cnt_reg = -1
        for scan in range(loop_pc + 4, min(loop_pc + 96, self.mem_size - 8), 4):
            ins_addi = struct.unpack_from("<I", self.mem, scan)[0]
            ins_bne = struct.unpack_from("<I", self.mem, scan + 4)[0]
            if (ins_addi & 0xFFF0707F) == 0xFFF00013:
                rd = (ins_addi >> 7) & 31
                rs1 = (ins_addi >> 15) & 31
                if rd != 0 and rd == rs1:
                    if (ins_bne & 0x01F0707F) == 0x00001063 and ((ins_bne >> 15) & 31) == rd:
                        b_imm = (
                            (((ins_bne >> 31) & 1) << 12)
                            | (((ins_bne >> 7) & 1) << 11)
                            | (((ins_bne >> 25) & 0x3F) << 5)
                            | (((ins_bne >> 8) & 0x0F) << 1)
                        )
                        if ((scan + 4 + _sxt(b_imm, 13)) & MASK32) == loop_pc:
                            branch_pc = scan + 4
                            cnt_reg = rd
                            break
        if branch_pc < 0:
            return False, "NO_LOOP_PATTERN", 0, 0

        trips = self.r[cnt_reg]
        body_pcs = list(range(loop_pc, branch_pc - 4, 4))
        body_len = len(body_pcs)
        if body_len == 0 or trips <= 0:
            return False, "TRIVIAL", 0, 0

        w_ref = trips * (body_len + 2)
        w_gnd = w_ground_k1_cost(trips, body_len)
        if w_gnd >= w_ref:
            return False, "BELOW_CROSSOVER", 0, 0

        has_z2_32 = False
        has_f2 = False
        tracked: list[int] = []

        def _track(reg: int) -> bool:
            if reg == 0:
                return True
            if reg not in tracked:
                if len(tracked) >= 4:
                    return False
                tracked.append(reg)
            return True

        for p in body_pcs:
            ins = struct.unpack_from("<I", self.mem, p)[0]
            op = ins & 0x7F
            rd = (ins >> 7) & 31
            f3 = (ins >> 12) & 7
            rs1 = (ins >> 15) & 31
            rs2 = (ins >> 20) & 31
            f7 = ins >> 25

            if op in (0x03, 0x23, 0x73, 0x63, 0x6F, 0x67):
                return False, "REFUSED_MEMORY_OR_SYSCALL", 0, 0
            if rd == cnt_reg or rs1 == cnt_reg or (op == 0x33 and rs2 == cnt_reg):
                return False, "REFUSED_COUNTER_COUPLED", 0, 0
            if op == 0x33 and f7 == 0x01:
                return False, "REFUSED_NONAFFINE_MUL", 0, 0

            if op == 0x13:
                if f3 == 0:
                    has_z2_32 = True
                elif f3 in (4, 5, 6, 7):
                    has_f2 = True
                elif f3 == 1:
                    pass  # SLLI is affine in BOTH Z/2^32Z and F_2^32!
                else:
                    return False, "REFUSED_NONAFFINE_OP", 0, 0
                if not (_track(rd) and _track(rs1)):
                    return False, "REFUSED_REGISTER_BUDGET", 0, 0
            elif op == 0x33:
                if f3 == 0 and f7 in (0x00, 0x20):
                    has_z2_32 = True
                elif f3 == 4 and f7 == 0x00:
                    has_f2 = True
                else:
                    return False, "REFUSED_NONAFFINE_OP", 0, 0
                if not (_track(rd) and _track(rs1) and _track(rs2)):
                    return False, "REFUSED_REGISTER_BUDGET", 0, 0
            elif op == 0x37:
                if not _track(rd):
                    return False, "REFUSED_REGISTER_BUDGET", 0, 0
            else:
                return False, "REFUSED_UNKNOWN", 0, 0

        if has_z2_32 and has_f2:
            return False, "REFUSED_MIXED_RING", 0, 0

        if not has_f2:
            # Pure Z/2^32Z Homogeneous Affine Lift
            k_dim = len(tracked) + 1
            mat = [[1 if i == j else 0 for j in range(k_dim)] for i in range(k_dim)]
            for p in body_pcs:
                ins = struct.unpack_from("<I", self.mem, p)[0]
                op = ins & 0x7F
                rd = (ins >> 7) & 31
                if rd == 0:
                    continue
                d_idx = tracked.index(rd)
                f3 = (ins >> 12) & 7
                rs1 = (ins >> 15) & 31
                s1_idx = tracked.index(rs1) if rs1 != 0 else -1
                new_row = [0] * k_dim
                if op == 0x37:
                    new_row[-1] = ins & 0xFFFFF000
                elif op == 0x13 and f3 == 0:
                    imm = _sxt(ins >> 20, 12) & MASK32
                    if s1_idx >= 0:
                        new_row = list(mat[s1_idx])
                    new_row[-1] = (new_row[-1] + imm) & MASK32
                elif op == 0x13 and f3 == 1:
                    sh = (ins >> 20) & 31
                    if s1_idx >= 0:
                        new_row = [(v << sh) & MASK32 for v in mat[s1_idx]]
                elif op == 0x33 and f3 == 0:
                    rs2 = (ins >> 20) & 31
                    s2_idx = tracked.index(rs2) if rs2 != 0 else -1
                    is_sub = ((ins >> 30) & 1) == 1
                    for col in range(k_dim):
                        a_v = mat[s1_idx][col] if s1_idx >= 0 else 0
                        b_v = mat[s2_idx][col] if s2_idx >= 0 else 0
                        new_row[col] = ((a_v - b_v) if is_sub else (a_v + b_v)) & MASK32
                mat[d_idx] = new_row

            if collect_capsules is not None or capsule_interpreter != "auto":
                block_bytes = bytes(self.mem[loop_pc : branch_pc + 4])
                anchor = ExternalSpaceAnchor(
                    space_id="rv32:guest-ram",
                    offset=loop_pc,
                    length=len(block_bytes),
                    sha256=sha256_hex(block_bytes),
                    scope="OBSERVED_RANGE",
                )
                pre_cap = KeyStateCapsule.from_affine_z32(
                    capsule_id=f"rv32.z32.0x{loop_pc:x}",
                    values=[self.r[reg] for reg in tracked] + [1],
                    matrix=mat,
                    clock_id="rv32.loop",
                    origin=0,
                    stride=1,
                    tick=0,
                    intention_scope="rv32:basic-block-z32",
                    rv32_meta={
                        "cnt_reg": cnt_reg,
                        "loop_pc": loop_pc,
                        "reg_ids": list(tracked),
                        "trips_remaining": trips,
                    },
                    external_anchors=(anchor,),
                )
                post_cap, nav_rep = pre_cap.navigate(trips, interpreter=capsule_interpreter)
                new_vals = post_cap.state["values"]
                for i, reg in enumerate(tracked):
                    self.r[reg] = int(new_vals[i]) & MASK32
                if collect_capsules is not None:
                    collect_capsules.append(
                        {
                            "navigation": nav_rep,
                            "post_capsule": post_cap.to_dict(),
                            "pre_capsule": pre_cap.to_dict(),
                        }
                    )
            elif len(tracked) == 1:
                a_coeff = mat[0][0]
                c_coeff = mat[0][1]
                self.r[tracked[0]] = BRIDGE.lcg_jump_u64(a_coeff, c_coeff, 1 << 32, self.r[tracked[0]], trips)
            else:
                acc = [[1 if i == j else 0 for j in range(k_dim)] for i in range(k_dim)]
                cur = mat
                n = trips
                while n > 0:
                    if n & 1:
                        acc = _mat_mul_mod32(cur, acc)
                    n >>= 1
                    if n > 0:
                        cur = _mat_mul_mod32(cur, cur)
                vin = [self.r[reg] for reg in tracked] + [1]
                for i, reg in enumerate(tracked):
                    self.r[reg] = sum(acc[i][c] * vin[c] for c in range(k_dim)) & MASK32

            self.r[cnt_reg] = 0
            self.pc = (branch_pc + 4) & MASK32
            return True, "LIFTED_Z2_32_AFFINE", w_ref, w_gnd

        # Pure F_2^{32*k} Linear Lift -> Dispatch directly to `vl-core` Four-Russians 64-bit/128-bit GF(2) engine!
        total_bits = 32 * len(tracked)
        n_words = 1 if total_bits <= 64 else 2
        w_pad = 64 * n_words

        def _eval_f2_body(reg_vals: list[int]) -> list[int]:
            rv = list(reg_vals)
            for p in body_pcs:
                ins = struct.unpack_from("<I", self.mem, p)[0]
                op = ins & 0x7F
                rd = (ins >> 7) & 31
                if rd == 0:
                    continue
                d_idx = tracked.index(rd)
                f3 = (ins >> 12) & 7
                rs1 = (ins >> 15) & 31
                v1 = rv[tracked.index(rs1)] if rs1 != 0 else 0
                if op == 0x37:
                    rv[d_idx] = ins & 0xFFFFF000
                elif op == 0x13:
                    imm = _sxt(ins >> 20, 12) & MASK32
                    sh = imm & 31
                    if f3 == 4:
                        rv[d_idx] = v1 ^ imm
                    elif f3 == 6:
                        rv[d_idx] = v1 | imm
                    elif f3 == 7:
                        rv[d_idx] = v1 & imm
                    elif f3 == 1:
                        rv[d_idx] = (v1 << sh) & MASK32
                    elif f3 == 5:
                        if (ins >> 30) & 1:
                            s32 = _sxt(v1, 32)
                            rv[d_idx] = (s32 >> sh) & MASK32
                        else:
                            rv[d_idx] = v1 >> sh
                elif op == 0x33 and f3 == 4:
                    rs2 = (ins >> 20) & 31
                    v2 = rv[tracked.index(rs2)] if rs2 != 0 else 0
                    rv[d_idx] = v1 ^ v2
            return rv

        zero_out = _eval_f2_body([0] * len(tracked))
        b_mask = sum((zero_out[idx] & MASK32) << (32 * idx) for idx in range(len(tracked)))
        b_words = array("Q", ((b_mask >> (64 * u)) & ((1 << 64) - 1) for u in range(n_words)))

        a_cols = array("Q", [0]) * (w_pad * n_words)
        for j in range(total_bits):
            reg_j, bit_j = divmod(j, 32)
            probe_in = [0] * len(tracked)
            probe_in[reg_j] = 1 << bit_j
            probe_out = _eval_f2_body(probe_in)
            col_mask = sum((probe_out[idx] & MASK32) << (32 * idx) for idx in range(len(tracked))) ^ b_mask
            for u in range(n_words):
                a_cols[j * n_words + u] = (col_mask >> (64 * u)) & ((1 << 64) - 1)

        x0_mask = sum((self.r[tracked[idx]] & MASK32) << (32 * idx) for idx in range(len(tracked)))
        x0_words = array("Q", ((x0_mask >> (64 * u)) & ((1 << 64) - 1) for u in range(n_words)))
        if collect_capsules is not None or capsule_interpreter != "auto":
            block_bytes = bytes(self.mem[loop_pc : branch_pc + 4])
            anchor = ExternalSpaceAnchor(
                space_id="rv32:guest-ram",
                offset=loop_pc,
                length=len(block_bytes),
                sha256=sha256_hex(block_bytes),
                scope="OBSERVED_RANGE",
            )
            pre_cap = KeyStateCapsule.from_gf2_affine(
                capsule_id=f"rv32.gf2.0x{loop_pc:x}",
                n_words=n_words,
                x_words=list(x0_words),
                b_words=list(b_words),
                a_cols=list(a_cols),
                clock_id="rv32.loop",
                origin=0,
                stride=1,
                tick=0,
                intention_scope="rv32:basic-block-gf2",
                rv32_meta={
                    "cnt_reg": cnt_reg,
                    "loop_pc": loop_pc,
                    "reg_ids": list(tracked),
                    "trips_remaining": trips,
                },
                external_anchors=(anchor,),
            )
            post_cap, nav_rep = pre_cap.navigate(trips, interpreter=capsule_interpreter)
            xt_words_int = [int(w, 10) for w in post_cap.state["words_dec"]]
            xt_mask = sum(xt_words_int[u] << (64 * u) for u in range(n_words))
            if collect_capsules is not None:
                collect_capsules.append(
                    {
                        "navigation": nav_rep,
                        "post_capsule": post_cap.to_dict(),
                        "pre_capsule": pre_cap.to_dict(),
                    }
                )
        else:
            xt_words = BRIDGE.gf2_affine_pow_u64(a_cols, b_words, x0_words, n_words, trips)
            xt_mask = sum(int(xt_words[u]) << (64 * u) for u in range(n_words))
        for idx, reg in enumerate(tracked):
            self.r[reg] = (xt_mask >> (32 * idx)) & MASK32

        self.r[cnt_reg] = 0
        self.pc = (branch_pc + 4) & MASK32
        return True, "LIFTED_F2_LINEAR", w_ref, w_gnd

    def run(
        self,
        *,
        enable_lifting: bool = False,
        max_steps: int = 10_000_000,
        capsule_interpreter: str = "auto",
        collect_capsules: list[dict[str, object]] | None = None,
    ) -> Rv32RunReport:
        steps = 0
        retired = 0
        work = 0
        lifts_applied = 0
        lifts_refused = 0
        last_status = "NONE"
        last_checked_pc = -1

        while True:
            if steps >= max_steps:
                raise RuntimeError("RV32IM step budget exceeded.")
            if (self.pc & 3) != 0 or self.pc < 0 or self.pc + 4 > self.mem_size:
                raise RuntimeError(f"RV32IM misaligned or out-of-bounds PC 0x{self.pc:08x}.")
            if enable_lifting and self.pc != last_checked_pc:
                lifted, st, r_add, w_add = self._try_lift_loop(
                    self.pc,
                    capsule_interpreter=capsule_interpreter,
                    collect_capsules=collect_capsules,
                )
                if lifted:
                    retired += r_add
                    work += w_add
                    lifts_applied += 1
                    last_status = st
                    last_checked_pc = -1
                    continue
                if st.startswith("REFUSED_"):
                    lifts_refused += 1
                    last_status = st
                last_checked_pc = self.pc

            ins = struct.unpack_from("<I", self.mem, self.pc)[0]
            op = ins & 0x7F
            rd = (ins >> 7) & 31
            f3 = (ins >> 12) & 7
            rs1 = (ins >> 15) & 31
            rs2 = (ins >> 20) & 31
            f7 = ins >> 25
            v1 = self.r[rs1]
            v2 = self.r[rs2]
            next_pc = (self.pc + 4) & MASK32
            wb: int | None = None

            steps += 1
            retired += 1
            work += 1

            if op == 0x37:  # LUI
                wb = ins & 0xFFFFF000
            elif op == 0x17:  # AUIPC
                wb = (self.pc + (ins & 0xFFFFF000)) & MASK32
            elif op == 0x6F:  # JAL
                imm = (((ins >> 31) & 1) << 20) | (((ins >> 12) & 0xFF) << 12) | (((ins >> 20) & 1) << 11) | (((ins >> 21) & 0x3FF) << 1)
                wb = next_pc
                next_pc = (self.pc + _sxt(imm, 21)) & MASK32
                last_checked_pc = -1
            elif op == 0x67:  # JALR
                wb = next_pc
                next_pc = (v1 + _sxt(ins >> 20, 12)) & 0xFFFFFFFE
                last_checked_pc = -1
            elif op == 0x63:  # BRANCH
                imm = (((ins >> 31) & 1) << 12) | (((ins >> 7) & 1) << 11) | (((ins >> 25) & 0x3F) << 5) | (((ins >> 8) & 0x0F) << 1)
                take = False
                if f3 == 0:
                    take = v1 == v2
                elif f3 == 1:
                    take = v1 != v2
                elif f3 == 4:
                    take = _sxt(v1, 32) < _sxt(v2, 32)
                elif f3 == 5:
                    take = _sxt(v1, 32) >= _sxt(v2, 32)
                elif f3 == 6:
                    take = v1 < v2
                elif f3 == 7:
                    take = v1 >= v2
                if take:
                    next_pc = (self.pc + _sxt(imm, 13)) & MASK32
            elif op == 0x03:  # LOAD
                addr = (v1 + _sxt(ins >> 20, 12)) & MASK32
                if f3 == 2:
                    if addr + 4 > self.mem_size:
                        raise RuntimeError(f"RV32IM LW out of bounds at 0x{addr:08x}.")
                    wb = struct.unpack_from("<I", self.mem, addr)[0]
                elif f3 == 1:
                    if addr + 2 > self.mem_size:
                        raise RuntimeError(f"RV32IM LH out of bounds at 0x{addr:08x}.")
                    wb = _sxt(struct.unpack_from("<H", self.mem, addr)[0], 16) & MASK32
                elif f3 == 5:
                    if addr + 2 > self.mem_size:
                        raise RuntimeError(f"RV32IM LHU out of bounds at 0x{addr:08x}.")
                    wb = struct.unpack_from("<H", self.mem, addr)[0]
                elif f3 == 4:
                    if addr + 1 > self.mem_size:
                        raise RuntimeError(f"RV32IM LBU out of bounds at 0x{addr:08x}.")
                    wb = self.mem[addr]
                elif f3 == 0:
                    if addr + 1 > self.mem_size:
                        raise RuntimeError(f"RV32IM LB out of bounds at 0x{addr:08x}.")
                    wb = _sxt(self.mem[addr], 8) & MASK32
                else:
                    raise RuntimeError(f"Unsupported LOAD funct3={f3}.")
            elif op == 0x23:  # STORE
                imm = ((ins >> 25) << 5) | ((ins >> 7) & 31)
                addr = (v1 + _sxt(imm, 12)) & MASK32
                if f3 == 2:
                    if addr + 4 > self.mem_size:
                        raise RuntimeError(f"RV32IM SW out of bounds at 0x{addr:08x}.")
                    struct.pack_into("<I", self.mem, addr, v2)
                elif f3 == 1:
                    if addr + 2 > self.mem_size:
                        raise RuntimeError(f"RV32IM SH out of bounds at 0x{addr:08x}.")
                    struct.pack_into("<H", self.mem, addr, v2 & 0xFFFF)
                elif f3 == 0:
                    if addr + 1 > self.mem_size:
                        raise RuntimeError(f"RV32IM SB out of bounds at 0x{addr:08x}.")
                    self.mem[addr] = v2 & 0xFF
                else:
                    raise RuntimeError(f"Unsupported STORE funct3={f3}.")
            elif op == 0x13:  # OP-IMM
                imm = _sxt(ins >> 20, 12) & MASK32
                sh = imm & 31
                if f3 == 0:
                    wb = (v1 + imm) & MASK32
                elif f3 == 2:
                    wb = 1 if _sxt(v1, 32) < _sxt(imm, 32) else 0
                elif f3 == 3:
                    wb = 1 if v1 < imm else 0
                elif f3 == 4:
                    wb = v1 ^ imm
                elif f3 == 6:
                    wb = v1 | imm
                elif f3 == 7:
                    wb = v1 & imm
                elif f3 == 1:
                    wb = (v1 << sh) & MASK32
                elif f3 == 5:
                    wb = ((_sxt(v1, 32) >> sh) & MASK32) if ((ins >> 30) & 1) else (v1 >> sh)
            elif op == 0x33:  # OP / RV32M
                if f7 == 0x01:
                    s1 = _sxt(v1, 32)
                    s2 = _sxt(v2, 32)
                    if f3 == 0:
                        wb = (v1 * v2) & MASK32
                    elif f3 == 1:
                        wb = ((s1 * s2) >> 32) & MASK32
                    elif f3 == 2:
                        wb = ((s1 * v2) >> 32) & MASK32
                    elif f3 == 3:
                        wb = ((v1 * v2) >> 32) & MASK32
                    elif f3 == 4:
                        if v2 == 0:
                            wb = MASK32
                        elif v1 == 0x8000_0000 and v2 == MASK32:
                            wb = 0x8000_0000
                        else:
                            q_abs = abs(s1) // abs(s2)
                            wb = (-q_abs if (s1 < 0) ^ (s2 < 0) else q_abs) & MASK32
                    elif f3 == 5:
                        wb = MASK32 if v2 == 0 else (v1 // v2)
                    elif f3 == 6:
                        if v2 == 0:
                            wb = v1
                        elif v1 == 0x8000_0000 and v2 == MASK32:
                            wb = 0
                        else:
                            q_abs = abs(s1) // abs(s2)
                            q_trunc = -q_abs if (s1 < 0) ^ (s2 < 0) else q_abs
                            wb = (s1 - q_trunc * s2) & MASK32
                    elif f3 == 7:
                        wb = v1 if v2 == 0 else (v1 % v2)
                    else:
                        raise RuntimeError(f"Unsupported RV32M funct3={f3}.")
                else:
                    sh = v2 & 31
                    if f3 == 0:
                        wb = ((v1 - v2) if f7 == 0x20 else (v1 + v2)) & MASK32
                    elif f3 == 1:
                        wb = (v1 << sh) & MASK32
                    elif f3 == 2:
                        wb = 1 if _sxt(v1, 32) < _sxt(v2, 32) else 0
                    elif f3 == 3:
                        wb = 1 if v1 < v2 else 0
                    elif f3 == 4:
                        wb = v1 ^ v2
                    elif f3 == 5:
                        wb = ((_sxt(v1, 32) >> sh) & MASK32) if f7 == 0x20 else (v1 >> sh)
                    elif f3 == 6:
                        wb = v1 | v2
                    elif f3 == 7:
                        wb = v1 & v2
            elif op == 0x73:  # ECALL
                if self.r[17] in (93, 94):
                    return Rv32RunReport(
                        registers=tuple(self.r),
                        mem_sha256=sha256_hex(bytes(self.mem)),
                        exit_code=self.r[10] & 0xFF,
                        insn_retired=retired,
                        work_units=work,
                        lifts_applied=lifts_applied,
                        lifts_refused=lifts_refused,
                        last_lift_status=last_status,
                    )
                raise RuntimeError(f"Unsupported syscall {self.r[17]}.")
            else:
                raise RuntimeError(f"Unsupported opcode 0x{op:02x}.")

            if wb is not None and rd != 0:
                self.r[rd] = wb & MASK32
            self.r[0] = 0
            self.pc = next_pc


# ============================================================================
# 3. `SparseClock` Temporal Refinement (`VL-K` `refine.py`, O(|E| log |E|))
# ============================================================================

class SparseClock:
    r"""Evaluates a base affine modular schedule $x_{t+1} = (a x_t + b) \bmod 2^{32}$ perturbed by
    periodic sparse exception overrides $E \subseteq [0, m)$ ($|E| \le m/8$) in $O(|E|\log|E| + \log T)$."""

    def __init__(self, period_m: int, base_a: int, base_b: int, exceptions: Mapping[int, tuple[int, int]]) -> None:
        if period_m <= 0 or len(exceptions) > (period_m // 8):
            raise ValueError("SparseClock requires period_m > 0 and |exceptions| <= period_m // 8.")
        for k in exceptions:
            if type(k) is not int or not (0 <= k < period_m):
                raise ValueError(f"SparseClock exception tick {k!r} outside [0, {period_m}).")
        self.period_m = period_m
        self.base_a = base_a & MASK32
        self.base_b = base_b & MASK32
        self.exceptions = {int(k): (int(ab[0]) & MASK32, int(ab[1]) & MASK32) for k, ab in sorted(exceptions.items())}
        self._sorted_keys = sorted(self.exceptions.keys())
        self._period_a, self._period_b = self._compose_interval(0, period_m)

    def _base_pow(self, steps: int) -> tuple[int, int]:
        acc_a, acc_b = 1, 0
        cur_a, cur_b = self.base_a, self.base_b
        n = steps
        while n > 0:
            if n & 1:
                acc_a = (cur_a * acc_a) & MASK32
                acc_b = (cur_a * acc_b + cur_b) & MASK32
            cur_b = (cur_a * cur_b + cur_b) & MASK32
            cur_a = (cur_a * cur_a) & MASK32
            n >>= 1
        return acc_a, acc_b

    def _compose_interval(self, start_mod: int, end_mod: int) -> tuple[int, int]:
        if end_mod <= start_mod:
            return 1, 0
        lo = bisect.bisect_left(self._sorted_keys, start_mod)
        hi = bisect.bisect_left(self._sorted_keys, end_mod)
        acc_a, acc_b = 1, 0
        pos = start_mod
        for idx in range(lo, hi):
            exc_t = self._sorted_keys[idx]
            if exc_t > pos:
                ga, gb = self._base_pow(exc_t - pos)
                acc_a, acc_b = (ga * acc_a) & MASK32, (ga * acc_b + gb) & MASK32
            ea, eb = self.exceptions[exc_t]
            acc_a, acc_b = (ea * acc_a) & MASK32, (ea * acc_b + eb) & MASK32
            pos = exc_t + 1
        if end_mod > pos:
            ga, gb = self._base_pow(end_mod - pos)
            acc_a, acc_b = (ga * acc_a) & MASK32, (ga * acc_b + gb) & MASK32
        return acc_a, acc_b

    def advance(self, x0: int, total_ticks: int) -> int:
        if total_ticks < 0:
            raise ValueError("total_ticks must be >= 0.")
        full_periods, rem = divmod(total_ticks, self.period_m)
        # Power full period monoid in O(log full_periods)
        pa, pb = 1, 0
        ca, cb = self._period_a, self._period_b
        n = full_periods
        while n > 0:
            if n & 1:
                pa, pb = (ca * pa) & MASK32, (ca * pb + cb) & MASK32
            cb = (ca * cb + cb) & MASK32
            ca = (ca * ca) & MASK32
            n >>= 1
        val = (pa * (x0 & MASK32) + pb) & MASK32
        ra, rb = self._compose_interval(0, rem)
        return (ra * val + rb) & MASK32

    def step_reference(self, x0: int, total_ticks: int) -> int:
        cur = x0 & MASK32
        for t in range(total_ticks):
            r = t % self.period_m
            a, b = self.exceptions.get(r, (self.base_a, self.base_b))
            cur = (a * cur + b) & MASK32
        return cur


# ============================================================================
# 4. `ROPool` Copy-On-Write Page-Object Backing (`VL-K` `rvobjects.c`)
# ============================================================================

class ROPool:
    """Reference-counted 4 KiB Copy-On-Write page pool for zero-copy VM process forking."""

    PAGE_SIZE = 4096

    def __init__(self) -> None:
        self._objects: dict[int, bytearray] = {}
        self._refcounts: dict[int, int] = {}
        self._next_oid = 1
        self.cow_splits = 0

    def alloc_space(self, n_pages: int = 16) -> list[int]:
        ptable: list[int] = []
        for _ in range(n_pages):
            oid = self._next_oid
            self._next_oid += 1
            self._objects[oid] = bytearray(self.PAGE_SIZE)
            self._refcounts[oid] = 1
            ptable.append(oid)
        return ptable

    def fork_space(self, src_ptable: Sequence[int]) -> list[int]:
        for oid in src_ptable:
            self._refcounts[oid] += 1
        return list(src_ptable)

    def write_u32(self, ptable: list[int], addr: int, val: int) -> None:
        if addr < 0:
            raise ValueError("ROPool address must be >= 0.")
        p_idx, off = divmod(addr, self.PAGE_SIZE)
        if p_idx >= len(ptable) or off > self.PAGE_SIZE - 4:
            raise ValueError("ROPool write_u32 out of bounds or crosses 4 KiB page boundary.")
        oid = ptable[p_idx]
        if self._refcounts[oid] > 1:
            self._refcounts[oid] -= 1
            new_oid = self._next_oid
            self._next_oid += 1
            self._objects[new_oid] = bytearray(self._objects[oid])
            self._refcounts[new_oid] = 1
            ptable[p_idx] = new_oid
            oid = new_oid
            self.cow_splits += 1
        struct.pack_into("<I", self._objects[oid], off, val & MASK32)

    def read_u32(self, ptable: Sequence[int], addr: int) -> int:
        if addr < 0:
            raise ValueError("ROPool address must be >= 0.")
        p_idx, off = divmod(addr, self.PAGE_SIZE)
        if p_idx >= len(ptable) or off > self.PAGE_SIZE - 4:
            raise ValueError("ROPool read_u32 out of bounds or crosses 4 KiB page boundary.")
        return struct.unpack_from("<I", self._objects[ptable[p_idx]], off)[0]
