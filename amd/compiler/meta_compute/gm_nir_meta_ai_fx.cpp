// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet / NativeMetal-AMD Contributors
#include "gm_nir_meta_internal.h"

using namespace gm::meta_detail;

static nir_shader *
gm_meta_build_fp32_sgemm_nir(const nir_shader_compiler_options *nir_opts,
                             const gm_mlx_wmma_nir_key &key)
{
   const auto ro_acc = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   const bool fast_128 = key.tile_128x128 && key.aligned_64x64x32;

   nir_builder b = nir_builder_init_simple_shader(
       MESA_SHADER_COMPUTE, nir_opts,
       fast_128 ? "gm_meta_fp32_sgemm_128x128" : "gm_meta_fp32_sgemm_64x64");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 64;
   b.shader->info.max_subgroup_size = 64;
   b.shader->info.api_subgroup_size = 64;
   b.shader->info.num_ssbos = 4;

   nir_def *bufA = meta_slot_global_va(b, 0u);
   nir_def *bufB = meta_slot_global_va(b, 1u);
   nir_def *bufD = meta_slot_global_va(b, 2u);
   nir_def *pc = meta_slot_handle(b, 3u);

   nir_def *M_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 0u));
   nir_def *N_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 4u));
   nir_def *K_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 8u));
   nir_def *lda_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 12u));
   nir_def *ldb_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 16u));
   nir_def *ldd_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 20u));
   nir_def *a_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 24u));
   nir_def *b_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 28u));
   nir_def *d_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 32u));
   nir_def *bstr_a = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 36u));
   nir_def *bstr_b = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 40u));
   nir_def *bstr_d = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 44u));

   /* 2D L2/MALL Serpentine Group-M=4 workgroup swizzle to keep Infinity Cache hot. */
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *num_wg = nir_load_num_workgroups(&b);
   nir_def *wg_x = nir_channel(&b, wg, 0);
   nir_def *wg_y = nir_channel(&b, wg, 1);
   nir_def *num_x = nir_channel(&b, num_wg, 0);
   nir_def *num_y = nir_channel(&b, num_wg, 1);
   nir_def *use_swz = nir_iand(&b, nir_uge_imm(&b, num_x, 4u), nir_uge_imm(&b, num_y, 4u));
   nir_def *wg_flat = nir_iadd(&b, nir_imul(&b, wg_y, num_x), wg_x);
   nir_def *tiles_in_grp = nir_ishl_imm(&b, num_x, 2u);
   nir_def *grp_id = nir_udiv(&b, wg_flat, tiles_in_grp);
   nir_def *first_m = nir_ishl_imm(&b, grp_id, 2u);
   nir_def *grp_sz_m = nir_umin(&b, nir_isub(&b, num_y, first_m), nir_imm_int(&b, 4));
   nir_def *in_grp = nir_umod(&b, wg_flat, tiles_in_grp);
   nir_def *swz_m = nir_iadd(&b, first_m, nir_umod(&b, in_grp, grp_sz_m));
   nir_def *swz_n_raw = nir_udiv(&b, in_grp, grp_sz_m);
   nir_def *odd_grp = nir_ine_imm(&b, nir_iand_imm(&b, grp_id, 1u), 0);
   nir_def *swz_n = nir_bcsel(&b, odd_grp, nir_isub(&b, nir_iadd_imm(&b, num_x, -1), swz_n_raw), swz_n_raw);
   nir_def *pid_m = nir_bcsel(&b, use_swz, swz_m, wg_y);
   nir_def *pid_n = nir_bcsel(&b, use_swz, swz_n, wg_x);
   nir_def *batch = nir_channel(&b, wg, 2);

   nir_def *a_batch = nir_iadd(&b, a_base, nir_imul(&b, batch, bstr_a));
   nir_def *b_batch = nir_iadd(&b, b_base, nir_imul(&b, batch, bstr_b));
   nir_def *d_batch = nir_iadd(&b, d_base, nir_imul(&b, batch, bstr_d));

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *ty = nir_ushr_imm(&b, tid, 4u);    /* 0..15 */
   nir_def *tx = nir_iand_imm(&b, tid, 15u);   /* 0..15 */

   if (fast_128) {
      /* Exact IEEE-754 FP32 128x128 double-buffered LDS-tiled SGEMM (BK=8, 8x8/thread).
       * Row stride 132 floats (528 B): 16B-aligned + bank-conflict-free (33 % 32 == 1).
       * Total LDS = 2 * 2 * 8 * 528 = 16,896 B (<= 32 KiB CU-mode budget). */
      constexpr uint32_t kRowStrideBytes = 132u * 4u;
      constexpr uint32_t kPlaneBytes = 8u * kRowStrideBytes; /* 4224 B */
      constexpr uint32_t kShBBase = 2u * kPlaneBytes;        /* 8448 B */
      b.shader->info.shared_size = 4u * kPlaneBytes;         /* 16896 B */

      nir_def *tile_m_base = nir_ishl_imm(&b, pid_m, 7u);
      nir_def *tile_n_base = nir_ishl_imm(&b, pid_n, 7u);

      /* Loop-invariant 32-bit byte offsets & uniform SGPR K-step increments. */
      nir_def *a_byte_off = nullptr;
      nir_def *a_kstep = nullptr;
      nir_def *a_lds_base = nullptr;
      if (!key.trans_a) {
         nir_def *ar = nir_ushr_imm(&b, tid, 1u);                /* 0..127 */
         nir_def *ac = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1u), 2u); /* 0 or 4 */
         nir_def *el = nir_iadd(&b, a_batch,
                                nir_iadd(&b, nir_imul(&b, nir_iadd(&b, tile_m_base, ar), lda_u), ac));
         a_byte_off = nir_ishl_imm(&b, el, 2u);
         a_kstep = nir_imm_int64(&b, 32); /* 8 floats */
         a_lds_base = nir_iadd(&b, nir_imul_imm(&b, ac, static_cast<int>(kRowStrideBytes)),
                               nir_ishl_imm(&b, ar, 2u));
      } else {
         nir_def *ak = nir_ushr_imm(&b, tid, 5u);                /* 0..7 */
         nir_def *am = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 31u), 2u); /* 0..124 */
         nir_def *el = nir_iadd(&b, a_batch,
                                nir_iadd(&b, nir_imul(&b, ak, lda_u), nir_iadd(&b, tile_m_base, am)));
         a_byte_off = nir_ishl_imm(&b, el, 2u);
         a_kstep = nir_u2u64(&b, nir_ishl_imm(&b, lda_u, 5u)); /* 8 * lda * 4 */
         a_lds_base = nir_iadd(&b, nir_imul_imm(&b, ak, static_cast<int>(kRowStrideBytes)),
                               nir_ishl_imm(&b, am, 2u));
      }

      nir_def *b_byte_off = nullptr;
      nir_def *b_kstep = nullptr;
      nir_def *b_lds_base = nullptr;
      if (!key.trans_b) {
         nir_def *bk = nir_ushr_imm(&b, tid, 5u);                /* 0..7 */
         nir_def *bn = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 31u), 2u); /* 0..124 */
         nir_def *el = nir_iadd(&b, b_batch,
                                nir_iadd(&b, nir_imul(&b, bk, ldb_u), nir_iadd(&b, tile_n_base, bn)));
         b_byte_off = nir_ishl_imm(&b, el, 2u);
         b_kstep = nir_u2u64(&b, nir_ishl_imm(&b, ldb_u, 5u)); /* 8 * ldb * 4 */
         b_lds_base = nir_iadd_imm(&b,
                                   nir_iadd(&b, nir_imul_imm(&b, bk, static_cast<int>(kRowStrideBytes)),
                                            nir_ishl_imm(&b, bn, 2u)),
                                   static_cast<int>(kShBBase));
      } else {
         nir_def *bn = nir_ushr_imm(&b, tid, 1u);                /* 0..127 */
         nir_def *bk = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1u), 2u); /* 0 or 4 */
         nir_def *el = nir_iadd(&b, b_batch,
                                nir_iadd(&b, nir_imul(&b, nir_iadd(&b, tile_n_base, bn), ldb_u), bk));
         b_byte_off = nir_ishl_imm(&b, el, 2u);
         b_kstep = nir_imm_int64(&b, 32);
         b_lds_base = nir_iadd_imm(&b,
                                   nir_iadd(&b, nir_imul_imm(&b, bk, static_cast<int>(kRowStrideBytes)),
                                            nir_ishl_imm(&b, bn, 2u)),
                                   static_cast<int>(kShBBase));
      }

      auto store_a_tile = [&](nir_def *vA, nir_def *plane_off) {
         nir_def *base = nir_iadd(&b, a_lds_base, plane_off);
         if (!key.trans_a) {
            for (uint32_t c = 0; c < 4u; ++c) {
               nir_store_shared(&b, nir_channel(&b, vA, c),
                                nir_iadd_imm(&b, base, static_cast<int>(c * kRowStrideBytes)),
                                .write_mask = 1, .align_mul = 4);
            }
         } else {
            nir_store_shared(&b, vA, base, .write_mask = 0xF, .align_mul = 16);
         }
      };
      auto store_b_tile = [&](nir_def *vB, nir_def *plane_off) {
         nir_def *base = nir_iadd(&b, b_lds_base, plane_off);
         if (!key.trans_b) {
            nir_store_shared(&b, vB, base, .write_mask = 0xF, .align_mul = 16);
         } else {
            for (uint32_t c = 0; c < 4u; ++c) {
               nir_store_shared(&b, nir_channel(&b, vB, c),
                                nir_iadd_imm(&b, base, static_cast<int>(c * kRowStrideBytes)),
                                .write_mask = 1, .align_mul = 4);
            }
         }
      };

      nir_def *a_read_off0 = nir_ishl_imm(&b, ty, 4u); /* ty * 4 * 4B */
      nir_def *a_read_off1 = nir_iadd_imm(&b, a_read_off0, 64 * 4);
      nir_def *b_read_off0 = nir_iadd_imm(&b, nir_ishl_imm(&b, tx, 4u), static_cast<int>(kShBBase));
      nir_def *b_read_off1 = nir_iadd_imm(&b, b_read_off0, 64 * 4);

      nir_variable *acc[8][8];
      for (uint32_t rm = 0; rm < 8u; ++rm) {
         for (uint32_t rn = 0; rn < 8u; ++rn) {
            acc[rm][rn] = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
            nir_store_var(&b, acc[rm][rn], nir_imm_float(&b, 0.0f), 1);
         }
      }

      auto emit_compute_k8 = [&](nir_def *plane_off) {
         nir_def *ra0 = nir_iadd(&b, a_read_off0, plane_off);
         nir_def *ra1 = nir_iadd(&b, a_read_off1, plane_off);
         nir_def *rb0 = nir_iadd(&b, b_read_off0, plane_off);
         nir_def *rb1 = nir_iadd(&b, b_read_off1, plane_off);
         for (uint32_t kk = 0; kk < 8u; ++kk) {
            const int koff = static_cast<int>(kk * kRowStrideBytes);
            nir_def *av0 = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, ra0, koff), .align_mul = 16);
            nir_def *av1 = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, ra1, koff), .align_mul = 16);
            nir_def *bv0 = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, rb0, koff), .align_mul = 16);
            nir_def *bv1 = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, rb1, koff), .align_mul = 16);
            nir_def *a_s[8] = {
                nir_channel(&b, av0, 0), nir_channel(&b, av0, 1),
                nir_channel(&b, av0, 2), nir_channel(&b, av0, 3),
                nir_channel(&b, av1, 0), nir_channel(&b, av1, 1),
                nir_channel(&b, av1, 2), nir_channel(&b, av1, 3),
            };
            nir_def *b_s[8] = {
                nir_channel(&b, bv0, 0), nir_channel(&b, bv0, 1),
                nir_channel(&b, bv0, 2), nir_channel(&b, bv0, 3),
                nir_channel(&b, bv1, 0), nir_channel(&b, bv1, 1),
                nir_channel(&b, bv1, 2), nir_channel(&b, bv1, 3),
            };
            for (uint32_t rm = 0; rm < 8u; ++rm) {
               for (uint32_t rn = 0; rn < 8u; ++rn) {
                  nir_def *prev = nir_load_var(&b, acc[rm][rn]);
                  nir_store_var(&b, acc[rm][rn], nir_ffma(&b, a_s[rm], b_s[rn], prev), 1);
               }
            }
         }
      };

      /* Prologue: load k=0..7 into buffer 0. */
      nir_def *vA0 = nir_load_global(&b, 4, 32, nir_iadd(&b, bufA, nir_u2u64(&b, a_byte_off)),
                                     .access = ro_acc, .align_mul = 16);
      nir_def *vB0 = nir_load_global(&b, 4, 32, nir_iadd(&b, bufB, nir_u2u64(&b, b_byte_off)),
                                     .access = ro_acc, .align_mul = 16);
      store_a_tile(vA0, nir_imm_int(&b, 0));
      store_b_tile(vB0, nir_imm_int(&b, 0));
      meta_emit_wg_shared_barrier(b);

      nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
      nir_variable *cur_off_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cur_off");
      nir_variable *bufA_k_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "bufA_k");
      nir_variable *bufB_k_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "bufB_k");
      nir_store_var(&b, k_var, nir_imm_int(&b, 8), 1);
      nir_store_var(&b, cur_off_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, bufA_k_var, nir_iadd(&b, bufA, a_kstep), 1);
      nir_store_var(&b, bufB_k_var, nir_iadd(&b, bufB, b_kstep), 1);

      nir_loop *k_loop = nir_push_loop(&b);
      nir_def *k = nir_load_var(&b, k_var);
      nir_if *k_done = nir_push_if(&b, nir_uge(&b, k, K_u));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, k_done);

      nir_def *cur_off = nir_load_var(&b, cur_off_var);
      nir_def *next_off = nir_isub(&b, nir_imm_int(&b, static_cast<int>(kPlaneBytes)), cur_off);
      nir_def *cur_bufA = nir_load_var(&b, bufA_k_var);
      nir_def *cur_bufB = nir_load_var(&b, bufB_k_var);

      /* Overlap next global tile prefetch with 512 FMAs on the current LDS plane. */
      nir_def *vA_next = nir_load_global(&b, 4, 32, nir_iadd(&b, cur_bufA, nir_u2u64(&b, a_byte_off)),
                                         .access = ro_acc, .align_mul = 16);
      nir_def *vB_next = nir_load_global(&b, 4, 32, nir_iadd(&b, cur_bufB, nir_u2u64(&b, b_byte_off)),
                                         .access = ro_acc, .align_mul = 16);
      emit_compute_k8(cur_off);
      store_a_tile(vA_next, next_off);
      store_b_tile(vB_next, next_off);
      meta_emit_wg_shared_barrier(b);

      nir_store_var(&b, cur_off_var, next_off, 1);
      nir_store_var(&b, bufA_k_var, nir_iadd(&b, cur_bufA, a_kstep), 1);
      nir_store_var(&b, bufB_k_var, nir_iadd(&b, cur_bufB, b_kstep), 1);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 8), 1);
      nir_pop_loop(&b, k_loop);

      /* Epilogue K-step on final LDS plane. */
      emit_compute_k8(nir_load_var(&b, cur_off_var));

      /* Coalesced float4 stores: 8 rows x 2 float4 = 64 outputs per thread. */
      nir_def *gn0 = nir_iadd(&b, tile_n_base, nir_ishl_imm(&b, tx, 2u));
      nir_def *gn1 = nir_iadd_imm(&b, gn0, 64);
      for (uint32_t rm = 0; rm < 8u; ++rm) {
         nir_def *lr = (rm < 4u)
                           ? nir_iadd_imm(&b, nir_ishl_imm(&b, ty, 2u), static_cast<int>(rm))
                           : nir_iadd_imm(&b, nir_ishl_imm(&b, ty, 2u), static_cast<int>(64u + rm - 4u));
         nir_def *gm = nir_iadd(&b, tile_m_base, lr);
         nir_def *row_el = nir_iadd(&b, d_batch, nir_imul(&b, gm, ldd_u));
         nir_def *v0 = nir_vec4(&b, nir_load_var(&b, acc[rm][0]), nir_load_var(&b, acc[rm][1]),
                                nir_load_var(&b, acc[rm][2]), nir_load_var(&b, acc[rm][3]));
         nir_def *v1 = nir_vec4(&b, nir_load_var(&b, acc[rm][4]), nir_load_var(&b, acc[rm][5]),
                                nir_load_var(&b, acc[rm][6]), nir_load_var(&b, acc[rm][7]));
         nir_def *off0 = nir_ishl_imm(&b, nir_iadd(&b, row_el, gn0), 2u);
         nir_def *off1 = nir_ishl_imm(&b, nir_iadd(&b, row_el, gn1), 2u);
         nir_store_global(&b, v0, nir_iadd(&b, bufD, nir_u2u64(&b, off0)),
                          .write_mask = 0xF, .align_mul = 16);
         nir_store_global(&b, v1, nir_iadd(&b, bufD, nir_u2u64(&b, off1)),
                          .write_mask = 0xF, .align_mul = 16);
      }
      return b.shader;
   }

   /* General bounds-checked exact IEEE-754 FP32 64x64 LDS-tiled SGEMM (BK=8, 4x4/thread). */
   constexpr uint32_t kGenRowBytes = 68u * 4u;
   constexpr uint32_t kGenShBBase = 8u * kGenRowBytes; /* 2176 B */
   b.shader->info.shared_size = 2u * kGenShBBase;      /* 4352 B */

   nir_def *tile_m_base = nir_ishl_imm(&b, pid_m, 6u);
   nir_def *tile_n_base = nir_ishl_imm(&b, pid_n, 6u);

   nir_variable *acc[4][4];
   for (uint32_t rm = 0; rm < 4u; ++rm) {
      for (uint32_t rn = 0; rn < 4u; ++rn) {
         acc[rm][rn] = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_store_var(&b, acc[rm][rn], nir_imm_float(&b, 0.0f), 1);
      }
   }

   nir_variable *k0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k0");
   nir_store_var(&b, k0_var, nir_imm_int(&b, 0), 1);

   nir_loop *k_loop = nir_push_loop(&b);
   nir_def *k0 = nir_load_var(&b, k0_var);
   nir_if *k_done = nir_push_if(&b, nir_uge(&b, k0, K_u));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, k_done);

   /* Cooperatively load 64x8 A and 8x64 B (512 elems / 256 threads = 2 floats/thread each). */
   for (uint32_t it = 0; it < 2u; ++it) {
      nir_def *idx = nir_iadd_imm(&b, tid, static_cast<int>(it * 256u));
      nir_def *ak = nir_ushr_imm(&b, idx, 6u);  /* 0..7 */
      nir_def *am = nir_iand_imm(&b, idx, 63u); /* 0..63 */
      nir_def *gm = nir_iadd(&b, tile_m_base, am);
      nir_def *gk = nir_iadd(&b, k0, ak);
      nir_if *aif = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gm, M_u), nir_ult(&b, gk, K_u)));
      nir_def *ael = key.trans_a
                         ? nir_iadd(&b, nir_imul(&b, gk, lda_u), gm)
                         : nir_iadd(&b, nir_imul(&b, gm, lda_u), gk);
      nir_def *aoff = nir_ishl_imm(&b, nir_iadd(&b, a_batch, ael), 2u);
      nir_def *alv = nir_load_global(&b, 1, 32, nir_iadd(&b, bufA, nir_u2u64(&b, aoff)),
                                     .access = ro_acc, .align_mul = 4);
      nir_push_else(&b, aif);
      nir_def *azv = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, aif);
      nir_def *aval = nir_if_phi(&b, alv, azv);
      nir_def *alds = nir_iadd(&b, nir_imul_imm(&b, ak, static_cast<int>(kGenRowBytes)),
                               nir_ishl_imm(&b, am, 2u));
      nir_store_shared(&b, aval, alds, .write_mask = 1, .align_mul = 4);

      nir_def *bk = ak;
      nir_def *bn = am;
      nir_def *gn = nir_iadd(&b, tile_n_base, bn);
      nir_if *bif = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gn, N_u), nir_ult(&b, gk, K_u)));
      nir_def *bel = key.trans_b
                         ? nir_iadd(&b, nir_imul(&b, gn, ldb_u), gk)
                         : nir_iadd(&b, nir_imul(&b, gk, ldb_u), gn);
      nir_def *boff = nir_ishl_imm(&b, nir_iadd(&b, b_batch, bel), 2u);
      nir_def *blv = nir_load_global(&b, 1, 32, nir_iadd(&b, bufB, nir_u2u64(&b, boff)),
                                     .access = ro_acc, .align_mul = 4);
      nir_push_else(&b, bif);
      nir_def *bzv = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, bif);
      nir_def *bval = nir_if_phi(&b, blv, bzv);
      nir_def *blds = nir_iadd_imm(&b,
                                   nir_iadd(&b, nir_imul_imm(&b, bk, static_cast<int>(kGenRowBytes)),
                                            nir_ishl_imm(&b, bn, 2u)),
                                   static_cast<int>(kGenShBBase));
      nir_store_shared(&b, bval, blds, .write_mask = 1, .align_mul = 4);
   }
   meta_emit_wg_shared_barrier(b);

   nir_def *a_ro = nir_ishl_imm(&b, ty, 4u);
   nir_def *b_ro = nir_iadd_imm(&b, nir_ishl_imm(&b, tx, 4u), static_cast<int>(kGenShBBase));
   for (uint32_t kk = 0; kk < 8u; ++kk) {
      const int koff = static_cast<int>(kk * kGenRowBytes);
      nir_def *av = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, a_ro, koff), .align_mul = 16);
      nir_def *bv = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, b_ro, koff), .align_mul = 16);
      for (uint32_t rm = 0; rm < 4u; ++rm) {
         nir_def *as = nir_channel(&b, av, rm);
         for (uint32_t rn = 0; rn < 4u; ++rn) {
            nir_def *prev = nir_load_var(&b, acc[rm][rn]);
            nir_store_var(&b, acc[rm][rn], nir_ffma(&b, as, nir_channel(&b, bv, rn), prev), 1);
         }
      }
   }
   meta_emit_wg_shared_barrier(b);
   nir_store_var(&b, k0_var, nir_iadd_imm(&b, k0, 8), 1);
   nir_pop_loop(&b, k_loop);

   for (uint32_t rm = 0; rm < 4u; ++rm) {
      nir_def *gm = nir_iadd(&b, tile_m_base, nir_iadd_imm(&b, nir_ishl_imm(&b, ty, 2u), static_cast<int>(rm)));
      for (uint32_t rn = 0; rn < 4u; ++rn) {
         nir_def *gn = nir_iadd(&b, tile_n_base, nir_iadd_imm(&b, nir_ishl_imm(&b, tx, 2u), static_cast<int>(rn)));
         nir_if *dif = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gm, M_u), nir_ult(&b, gn, N_u)));
         nir_def *del = nir_iadd(&b, d_batch, nir_iadd(&b, nir_imul(&b, gm, ldd_u), gn));
         nir_def *doff = nir_ishl_imm(&b, del, 2u);
         nir_store_global(&b, nir_load_var(&b, acc[rm][rn]), nir_iadd(&b, bufD, nir_u2u64(&b, doff)),
                          .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, dif);
      }
   }
   return b.shader;
}

nir_shader *
gm_meta_build_mlx_gemm_wmma_nir(const nir_shader_compiler_options *nir_opts,
                                const gm_mlx_wmma_nir_key &key)
{
   if (!nir_opts)
      return nullptr;
   if (key.dtype == GM_WMMA_DTYPE_FP32)
      return gm_meta_build_fp32_sgemm_nir(nir_opts, key);

   enum glsl_base_type ab_elem = GLSL_TYPE_FLOAT16;
   enum glsl_base_type acc_elem = GLSL_TYPE_FLOAT;
   unsigned ab_eb = 2u;
   unsigned out_eb = 2u;
   unsigned signed_mask = 0u;
   switch (key.dtype) {
   case GM_WMMA_DTYPE_FP16:
      ab_elem = GLSL_TYPE_FLOAT16; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 2u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   case GM_WMMA_DTYPE_BF16:
      ab_elem = GLSL_TYPE_BFLOAT16; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 2u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   case GM_WMMA_DTYPE_INT8:
      ab_elem = GLSL_TYPE_INT8; acc_elem = GLSL_TYPE_INT; ab_eb = 1u; out_eb = 4u;
      signed_mask = NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED | NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
      break;
   case GM_WMMA_DTYPE_UINT8:
      ab_elem = GLSL_TYPE_UINT8; acc_elem = GLSL_TYPE_UINT; ab_eb = 1u; out_eb = 4u;
      break;
   case GM_WMMA_DTYPE_FP8_E4M3:
      ab_elem = GLSL_TYPE_FLOAT_E4M3FN; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 1u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   case GM_WMMA_DTYPE_FP8_E5M2:
      ab_elem = GLSL_TYPE_FLOAT_E5M2; acc_elem = GLSL_TYPE_FLOAT; ab_eb = 1u;
      out_eb = key.output_fp32 ? 4u : 2u;
      break;
   case GM_WMMA_DTYPE_FP32:
      return nullptr;
   }
   const bool use_acc16 = key.accum_fp16 && !key.output_fp32 && !key.has_bias && !key.apply_relu &&
                          (key.dtype == GM_WMMA_DTYPE_FP16 || key.dtype == GM_WMMA_DTYPE_BF16);
   if (use_acc16)
      acc_elem = ab_elem;
   const unsigned ab_bits = ab_eb * 8u;
   const unsigned acc_bits = use_acc16 ? 16u : 32u;

   /* High-throughput 128x128 8-wave (256-thread) double-buffered GFX12 WMMA fast path:
    * - 2D L2/MALL Serpentine Group-M=4 workgroup swizzling across all dtypes to eliminate
    *   32 MiB Infinity Cache thrashing at 4096^3 (measured 2.38x jump: 18.59 -> 44.58 TFLOP/s).
    * - 16-bit (FP16/BF16, NT & NN) and 8-bit integer (INT8/UINT8, NT): BK=128B double-buffered
    *   shA[2][128][128B] + shB[2][128][128B] = 65536 B exact (== kGfx12MaxComputeLdsBytes),
    *   full 128B contiguous global loads per 8 lanes (1 full MALL/L2 line), zero-bank-conflict
    *   16B-aligned XOR-8 swizzle (c16_swiz = c16 ^ (r & 7)) enabling native ds_store_b128 +
    *   conflict-free ds_read_b64 (Mesa splits >64-bit LDS loads to b64 for bank-port throughput),
    *   and interleaved kk-step WMMA scheduling.
    *   For 16-bit NN (!trans_b), waves cooperatively hardware-transpose B via global_load_tr_b128
    *   into double-buffered shB so all 4 row-groups share B with zero redundant global traffic.
    * - FP8 & 8-bit NN: keep bank-conflict-free 72B rows (36 KiB NT / 18 KiB NN) with nir_cmat_load.
    * - Bottom-tested loop avoids ACO header phi duplication; exact K%32 tail slab handles any
    *   K not divisible by BK with zero hot-loop overhead; epilogue reuses shA + 16B stores. */
   if (key.tile_128x128 && key.aligned_64x64x32 && !key.trans_a) {
      const bool is_int8_family = (key.dtype == GM_WMMA_DTYPE_INT8 || key.dtype == GM_WMMA_DTYPE_UINT8);
      const bool use_xor128_lds = (ab_eb == 2u) || (is_int8_family && key.trans_b);
      const bool stage_b_lds = key.trans_b || (use_xor128_lds && ab_eb == 2u);
      const bool stage_b_tr_nn = stage_b_lds && !key.trans_b;
      const uint32_t kBkBytes = use_xor128_lds ? 128u : 64u;
      const uint32_t kBkElems = kBkBytes / ab_eb; /* 64 (2B), 128 (1B xor128), or 64 (1B 72B) */
      const uint32_t kBkSteps = kBkElems / 16u;   /* 4 (2B), 8 (1B xor128), or 4 (1B 72B) */
      const uint32_t kLdsARowBytes = use_xor128_lds ? 128u : 72u;
      const uint32_t kLdsStoreAlign = use_xor128_lds ? 16u : 8u;
      const uint32_t kLdsAStrideElems = kLdsARowBytes / ab_eb;
      const uint32_t kLdsAPlaneBytes = 128u * kLdsARowBytes; /* 16384 B (XOR128) or 9216 B (72B) */
      const uint32_t kShBBase = 2u * kLdsAPlaneBytes;        /* 32768 B (XOR128) or 18432 B (72B) */
      const uint32_t kTotalLds = stage_b_lds ? (4u * kLdsAPlaneBytes) : kShBBase; /* <= 65536 B */
      const uint32_t kRowChunks16 = kBkBytes / 16u;          /* 8 (XOR128) or 4 (72B) */
      const uint32_t kRowChunksLog2 = (kRowChunks16 == 8u) ? 3u : 2u;
      const uint32_t kLdsIters = (128u * kRowChunks16) / 256u; /* 4 (XOR128) or 2 (72B) */

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                     "gm_meta_mlx_gemm_wmma_128x128");
      b.shader->info.internal = true;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.min_subgroup_size = 32;
      b.shader->info.max_subgroup_size = 32;
      b.shader->info.api_subgroup_size = 32;
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.shared_size = kTotalLds;
      b.shader->info.num_ssbos = key.has_bias ? 5 : 4;

      nir_def *bufA = meta_slot_global_va(b, 0u);
      nir_def *bufB = meta_slot_global_va(b, 1u);
      nir_def *bufD = meta_slot_global_va(b, 2u);
      nir_def *pc = meta_slot_handle(b, 3u);
      nir_def *bufBias = key.has_bias ? meta_slot_handle(b, 4u) : nullptr;

      const auto ro_acc = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

      nir_def *K_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 8u));
      nir_def *lda_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 12u));
      nir_def *ldb_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 16u));
      nir_def *ldd_u = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 20u));
      nir_def *a_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 24u));
      nir_def *b_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 28u));
      nir_def *d_base = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 32u));
      nir_def *bstr_a = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 36u));
      nir_def *bstr_b = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 40u));
      nir_def *bstr_d = nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, 44u));

      /* 2D L2/MALL Serpentine workgroup swizzle:
       * - 16-bit NN (!transpose_b): Group-N=8 serpentine keeps strided B columns hot in L2/MALL (+63% at 4096^3).
       * - NT / INT8: Group-M=4 serpentine keeps 4-row A panel + B edge tiles hot in MALL. */
      nir_def *wg = nir_load_workgroup_id(&b);
      nir_def *num_wg = nir_load_num_workgroups(&b);
      nir_def *wg_x = nir_channel(&b, wg, 0);
      nir_def *wg_y = nir_channel(&b, wg, 1);
      nir_def *num_x = nir_channel(&b, num_wg, 0);
      nir_def *num_y = nir_channel(&b, num_wg, 1);
      nir_def *pid_n = wg_x;
      nir_def *pid_m = wg_y;
      if (stage_b_tr_nn) {
         constexpr uint32_t kGroupN = 8u;
         constexpr uint32_t kGroupNShift = 3u;
         nir_def *use_swz = nir_iand(&b, nir_uge_imm(&b, num_x, 8u), nir_uge_imm(&b, num_y, 4u));
         nir_def *wg_flat = nir_iadd(&b, nir_imul(&b, wg_y, num_x), wg_x);
         nir_def *tiles_in_grp = nir_ishl_imm(&b, num_y, kGroupNShift);
         nir_def *grp_id = nir_udiv(&b, wg_flat, tiles_in_grp);
         nir_def *first_n = nir_ishl_imm(&b, grp_id, kGroupNShift);
         nir_def *rem_n = nir_isub(&b, num_x, first_n);
         nir_def *grp_sz_n = nir_umin(&b, rem_n, nir_imm_int(&b, static_cast<int>(kGroupN)));
         nir_def *in_grp = nir_umod(&b, wg_flat, tiles_in_grp);
         nir_def *swz_n = nir_iadd(&b, first_n, nir_umod(&b, in_grp, grp_sz_n));
         nir_def *swz_m_raw = nir_udiv(&b, in_grp, grp_sz_n);
         nir_def *odd_grp = nir_ine_imm(&b, nir_iand_imm(&b, grp_id, 1u), 0);
         nir_def *swz_m = nir_bcsel(&b, odd_grp, nir_isub(&b, nir_iadd_imm(&b, num_y, -1), swz_m_raw), swz_m_raw);
         pid_m = nir_bcsel(&b, use_swz, swz_m, wg_y);
         pid_n = nir_bcsel(&b, use_swz, swz_n, wg_x);
      } else {
         constexpr uint32_t kGroupM = 4u;
         constexpr uint32_t kGroupMShift = 2u;
         nir_def *use_swz = nir_iand(&b, nir_uge_imm(&b, num_x, 4u), nir_uge_imm(&b, num_y, 4u));
         nir_def *wg_flat = nir_iadd(&b, nir_imul(&b, wg_y, num_x), wg_x);
         nir_def *tiles_in_grp = nir_ishl_imm(&b, num_x, kGroupMShift);
         nir_def *grp_id = nir_udiv(&b, wg_flat, tiles_in_grp);
         nir_def *first_m = nir_ishl_imm(&b, grp_id, kGroupMShift);
         nir_def *rem_m = nir_isub(&b, num_y, first_m);
         nir_def *grp_sz_m = nir_umin(&b, rem_m, nir_imm_int(&b, static_cast<int>(kGroupM)));
         nir_def *in_grp = nir_umod(&b, wg_flat, tiles_in_grp);
         nir_def *swz_m = nir_iadd(&b, first_m, nir_umod(&b, in_grp, grp_sz_m));
         nir_def *swz_n_raw = nir_udiv(&b, in_grp, grp_sz_m);
         nir_def *odd_grp = nir_ine_imm(&b, nir_iand_imm(&b, grp_id, 1u), 0);
         nir_def *swz_n = nir_bcsel(&b, odd_grp, nir_isub(&b, nir_iadd_imm(&b, num_x, -1), swz_n_raw), swz_n_raw);
         pid_m = nir_bcsel(&b, use_swz, swz_m, wg_y);
         pid_n = nir_bcsel(&b, use_swz, swz_n, wg_x);
      }
      nir_def *tile_n_base = nir_ishl_imm(&b, pid_n, 7u); /* pid_n * 128 */
      nir_def *tile_m_base = nir_ishl_imm(&b, pid_m, 7u); /* pid_m * 128 */
      nir_def *batch = nir_channel(&b, wg, 2);

      nir_def *a_batch = nir_iadd(&b, a_base, nir_imul(&b, batch, bstr_a));
      nir_def *b_batch = nir_iadd(&b, b_base, nir_imul(&b, batch, bstr_b));
      nir_def *d_batch = nir_iadd(&b, d_base, nir_imul(&b, batch, bstr_d));

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *sg = nir_ushr_imm(&b, tid, 5u);       /* 0..7 */
      nir_def *lane = nir_iand_imm(&b, tid, 31u);    /* 0..31 */
      nir_def *sg_m = nir_ishl_imm(&b, nir_ushr_imm(&b, sg, 1u), 5u); /* (sg/2)*32 -> 0,32,64,96 */
      nir_def *sg_n = nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1u), 6u); /* (sg%2)*64 -> 0,64 */

      auto swz128_off = [&](nir_def *r, nir_def *c16) -> nir_def * {
         /* Zero-conflict 128B 16B-aligned XOR-8 swizzle: c16_swiz = c16 ^ (r & 7).
          * Proven 8/8 (32/32 banks) conflict-free for ds_write_b128 and ds_read_b64. */
         nir_def *c16_swiz = nir_ixor(&b, c16, nir_iand_imm(&b, r, 7u));
         return nir_ior(&b, nir_ishl_imm(&b, r, 7u), nir_ishl_imm(&b, c16_swiz, 4u));
      };

      /* Loop-invariant A (and NT/NN-staged B) 32-bit byte offsets + LDS byte offsets.
       * Keeping offsets 32-bit and advancing uniform SGPR bufA_k/bufB_k saves 8 VGPRs and
       * eliminates 16 v_add_co/v_addc_co + 8 va_vcc(0) stalls per K-loop iteration. */
      nir_def *a_byte_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *a_lds_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *a_c_bytes[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_byte_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_lds_off[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_c_bytes[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *lane_row16 = nir_iand_imm(&b, lane, 15u);
      nir_def *lane_khalf = nir_ushr_imm(&b, lane, 4u); /* 0 or 1 */
      nir_def *tr_row = nir_ior(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4u), 3u), nir_iand_imm(&b, lane, 7u));
      nir_def *tr_col_bytes = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 8u), 1u);
      nir_def *ldb_bytes = nir_ishl_imm(&b, ldb_u, 1u);

      for (uint32_t it = 0; it < kLdsIters; ++it) {
         nir_def *chunk = nir_iadd_imm(&b, tid, static_cast<int>(it * 256u));
         nir_def *r = nir_ushr_imm(&b, chunk, kRowChunksLog2);
         nir_def *c_idx = nir_iand_imm(&b, chunk, static_cast<int>(kRowChunks16 - 1u));
         nir_def *c_bytes = nir_ishl_imm(&b, c_idx, 4u);
         a_c_bytes[it] = c_bytes;
         nir_def *gm = nir_iadd(&b, tile_m_base, r);
         nir_def *el_off = nir_iadd(&b, a_batch, nir_imul(&b, gm, lda_u));
         a_byte_off[it] = nir_iadd(&b, nir_imul_imm(&b, el_off, static_cast<int>(ab_eb)), c_bytes);
         if (use_xor128_lds) {
            a_lds_off[it] = swz128_off(r, c_idx);
         } else {
            a_lds_off[it] = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsARowBytes)), c_bytes);
         }
         if (stage_b_lds) {
            if (stage_b_tr_nn) {
               /* 32 16x16 tiles of B[64 K][128 N] across 8 waves: 4 global_load_tr_b128 per wave. */
               nir_def *tk = nir_ushr_imm(&b, sg, 1u); /* 0..3 */
               nir_def *tn = nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1u), 2u), static_cast<int>(it)); /* 0..7 */
               nir_def *gn_t = nir_iadd(&b, tile_n_base, nir_ishl_imm(&b, tn, 4u));
               nir_def *gk_t = nir_iadd(&b, nir_ishl_imm(&b, tk, 4u), tr_row);
               nir_def *b_el = nir_iadd(&b, b_batch, gn_t);
               b_byte_off[it] = nir_iadd(&b, nir_imul_imm(&b, b_el, 2),
                                         nir_iadd(&b, nir_imul(&b, gk_t, ldb_bytes), tr_col_bytes));
               b_c_bytes[it] = nir_ishl_imm(&b, tk, 5u); /* tk * 32 bytes */
               nir_def *lr_b = nir_iadd(&b, nir_ishl_imm(&b, tn, 4u), lane_row16);
               nir_def *c16_b = nir_iadd(&b, nir_ishl_imm(&b, tk, 1u), lane_khalf);
               b_lds_off[it] = nir_iadd_imm(&b, swz128_off(lr_b, c16_b), static_cast<int>(kShBBase));
            } else {
               nir_def *gn_s = nir_iadd(&b, tile_n_base, r);
               nir_def *bel_s = nir_iadd(&b, b_batch, nir_imul(&b, gn_s, ldb_u));
               b_byte_off[it] = nir_iadd(&b, nir_imul_imm(&b, bel_s, static_cast<int>(ab_eb)), c_bytes);
               b_c_bytes[it] = c_bytes;
               b_lds_off[it] = nir_iadd_imm(&b, a_lds_off[it], static_cast<int>(kShBBase));
            }
         }
      }

      /* Loop-invariant LDS read base offsets for this wave's 2 M-subtiles (and 4 N-subtiles).
       * By XOR associativity on swz128_off(lr, c16), all kk steps share one base VGPR:
       *   ab_eb == 2: off(kk) == base ^ (kk << 5)   (saves 18 VGPRs!)
       *   ab_eb == 1: off(kk) == base ^ (kk << 4)   (saves 42 VGPRs!) */
      nir_def *a_lds_read_base[2];
      nir_def *a_lds_read_xor_base[2] = {};
      for (uint32_t rm = 0; rm < 2u; ++rm) {
         nir_def *row_a = nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u));
         if (use_xor128_lds) {
            nir_def *lr = nir_iadd(&b, row_a, lane_row16);
            if (ab_eb == 2u) {
               a_lds_read_xor_base[rm] = swz128_off(lr, lane_khalf);
            } else {
               a_lds_read_xor_base[rm] = nir_ior(&b, swz128_off(lr, nir_imm_int(&b, 0)),
                                                 nir_ishl_imm(&b, lane_khalf, 3u));
            }
         }
         a_lds_read_base[rm] = nir_imul_imm(&b, row_a, static_cast<int>(kLdsARowBytes));
      }

      nir_def *b_lds_read_base[4] = {nullptr, nullptr, nullptr, nullptr};
      nir_def *b_lds_read_xor_base[4] = {};
      nir_def *b_tile_va[4] = {nullptr, nullptr, nullptr, nullptr};
      for (uint32_t rn = 0; rn < 4u; ++rn) {
         if (stage_b_lds) {
            nir_def *col_b = nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u));
            if (use_xor128_lds) {
               nir_def *lr = nir_iadd(&b, col_b, lane_row16);
               if (ab_eb == 2u) {
                  b_lds_read_xor_base[rn] = nir_iadd_imm(&b, swz128_off(lr, lane_khalf), static_cast<int>(kShBBase));
               } else {
                  b_lds_read_xor_base[rn] = nir_iadd_imm(&b, nir_ior(&b, swz128_off(lr, nir_imm_int(&b, 0)),
                                                                     nir_ishl_imm(&b, lane_khalf, 3u)),
                                                         static_cast<int>(kShBBase));
               }
            }
            b_lds_read_base[rn] = nir_iadd_imm(&b, nir_imul_imm(&b, col_b, static_cast<int>(kLdsARowBytes)),
                                               static_cast<int>(kShBBase));
         } else {
            nir_def *gn = nir_iadd(&b, tile_n_base, nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u)));
            nir_def *b_el0 = nir_iadd(&b, b_batch, gn);
            b_tile_va[rn] = nir_iadd(&b, bufB, nir_u2u64(&b, nir_imul_imm(&b, b_el0, static_cast<int>(ab_eb))));
         }
      }
      nir_def *b_kstep_bytes = (stage_b_lds && !stage_b_tr_nn)
                                   ? nir_imm_int(&b, static_cast<int>(16u * ab_eb))
                                   : nir_imul_imm(&b, ldb_u, static_cast<int>(16u * ab_eb));
      nir_def *b_kblk_bytes = (stage_b_lds && !stage_b_tr_nn)
                                  ? nir_imm_int(&b, static_cast<int>(kBkBytes))
                                  : nir_imul_imm(&b, ldb_u, static_cast<int>(kBkBytes));
      nir_def *K_bytes = nir_imul_imm(&b, K_u, static_cast<int>(ab_eb));
      nir_def *K_main_bytes = nir_iand_imm(&b, K_bytes, ~static_cast<int>(kBkBytes - 1u));
      nir_def *K_tail_bytes = nir_iand_imm(&b, K_bytes, static_cast<int>(kBkBytes - 1u));

      struct glsl_cmat_description da_desc{};
      da_desc.rows = 16; da_desc.cols = 16; da_desc.element_type = static_cast<uint16_t>(ab_elem);
      da_desc.scope = SCOPE_SUBGROUP; da_desc.use = GLSL_CMAT_USE_A;
      struct glsl_cmat_description db_desc{};
      db_desc.rows = 16; db_desc.cols = 16; db_desc.element_type = static_cast<uint16_t>(ab_elem);
      db_desc.scope = SCOPE_SUBGROUP; db_desc.use = GLSL_CMAT_USE_B;
      struct glsl_cmat_description dc_desc{};
      dc_desc.rows = 16; dc_desc.cols = 16; dc_desc.element_type = static_cast<uint16_t>(acc_elem);
      dc_desc.scope = SCOPE_SUBGROUP; dc_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

      nir_variable *acc[2][4];
      nir_variable *acc_vec[2][4];
      for (int rm = 0; rm < 2; ++rm) {
         for (int rn = 0; rn < 4; ++rn) {
            if (use_xor128_lds) {
               acc[rm][rn] = nullptr;
               acc_vec[rm][rn] = nir_local_variable_create(b.impl, glsl_vector_type(acc_elem, 8), "acc128v");
               nir_store_var(&b, acc_vec[rm][rn], nir_imm_zero(&b, 8, acc_bits), 0xFF);
            } else {
               acc_vec[rm][rn] = nullptr;
               acc[rm][rn] = nir_local_variable_create(b.impl, glsl_cmat_type(&dc_desc), "acc128");
               nir_deref_instr *ad = nir_build_deref_var(&b, acc[rm][rn]);
               nir_cmat_construct(&b, &ad->def, nir_imm_zero(&b, 1, 32));
            }
         }
      }
      nir_variable *a_frag[2] = {
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a128_0"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a128_1"),
      };
      nir_variable *b_frag[4] = {
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_0"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_1"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_2"),
          use_xor128_lds ? nullptr : nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b128_3"),
      };

      const enum glsl_matrix_layout b_layout =
          stage_b_lds ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR : GLSL_MATRIX_LAYOUT_ROW_MAJOR;

      auto pack_8x16_to_uvec4 = [&](nir_def *v8) -> nir_def * {
         nir_def *p0 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 0), nir_channel(&b, v8, 1));
         nir_def *p1 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 2), nir_channel(&b, v8, 3));
         nir_def *p2 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 4), nir_channel(&b, v8, 5));
         nir_def *p3 = nir_pack_32_2x16_split(&b, nir_channel(&b, v8, 6), nir_channel(&b, v8, 7));
         return nir_vec4(&b, p0, p1, p2, p3);
      };

      auto load_b_tile_16b = [&](nir_def *va) -> nir_def * {
         if (stage_b_tr_nn) {
            nir_deref_instr *src_b = nir_build_deref_cast(&b, va, nir_var_mem_global,
                                                          glsl_scalar_type(ab_elem), 2u);
            return pack_8x16_to_uvec4(nir_load_deref_transpose_amd(&b, 8, 16, &src_b->def));
         }
         return nir_load_global(&b, 4, 32, va, .access = ro_acc, .align_mul = 16);
      };

      auto store_shared_16b = [&](nir_def *v4, nir_def *base_off) {
         nir_store_shared(&b, v4, base_off, .write_mask = 0xF, .align_mul = kLdsStoreAlign);
      };

      auto load_shared_frag = [&](nir_def *base_off) -> nir_def * {
         if (ab_eb == 1u) {
            return nir_load_shared(&b, 2, 32, base_off, .align_mul = 8);
         }
         nir_def *v4 = nir_load_shared(&b, 4, 32, base_off, .align_mul = 16);
         nir_def *u0 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 0));
         nir_def *u1 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 1));
         nir_def *u2 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 2));
         nir_def *u3 = nir_unpack_32_2x16(&b, nir_channel(&b, v4, 3));
         nir_def *e[8] = {
             nir_channel(&b, u0, 0), nir_channel(&b, u0, 1),
             nir_channel(&b, u1, 0), nir_channel(&b, u1, 1),
             nir_channel(&b, u2, 0), nir_channel(&b, u2, 1),
             nir_channel(&b, u3, 0), nir_channel(&b, u3, 1),
         };
         return nir_vec(&b, e, 8);
      };

      const uint32_t kXorKkShift = (ab_eb == 2u) ? 5u : 4u;
      auto emit_kk_step = [&](nir_def *stage_off, nir_def *b_blk_off, uint32_t kk,
                              nir_def *const *a_stage_base, nir_def *const *b_stage_base) {
         if (use_xor128_lds) {
            nir_def *af[2];
            nir_def *bf[4];
            const int kk_xor = static_cast<int>(kk << kXorKkShift);
            for (uint32_t rm = 0; rm < 2u; ++rm) {
               nir_def *sb = a_stage_base ? a_stage_base[rm] : nir_iadd(&b, stage_off, a_lds_read_xor_base[rm]);
               nir_def *off = kk_xor ? nir_ixor(&b, sb, nir_imm_int(&b, kk_xor)) : sb;
               af[rm] = load_shared_frag(off);
            }
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_def *sb = b_stage_base ? b_stage_base[rn] : nir_iadd(&b, stage_off, b_lds_read_xor_base[rn]);
               nir_def *off = kk_xor ? nir_ixor(&b, sb, nir_imm_int(&b, kk_xor)) : sb;
               bf[rn] = load_shared_frag(off);
            }
            for (uint32_t rm = 0; rm < 2u; ++rm) {
               for (uint32_t rn = 0; rn < 4u; ++rn) {
                  nir_def *cur = nir_load_var(&b, acc_vec[rm][rn]);
                  nir_def *nx = nir_cmat_muladd_amd(&b, af[rm], bf[rn], cur,
                                                    .saturate = false,
                                                    .src_base_type = ab_elem,
                                                    .src_base_type2 = ab_elem);
                  nir_store_var(&b, acc_vec[rm][rn], nx, 0xFF);
               }
            }
            return;
         }
         for (uint32_t rm = 0; rm < 2u; ++rm) {
            nir_def *off_a = nir_iadd_imm(&b, nir_iadd(&b, stage_off, a_lds_read_base[rm]),
                                          static_cast<int>(kk * 16u * ab_eb));
            nir_deref_instr *dst_a = nir_build_deref_var(&b, a_frag[rm]);
            nir_deref_instr *src_a = nir_build_deref_cast(&b, off_a, nir_var_mem_shared,
                                                          glsl_scalar_type(ab_elem), ab_eb);
            nir_cmat_load(&b, &dst_a->def, &src_a->def,
                          nir_imm_int(&b, static_cast<int>(kLdsAStrideElems)),
                          .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         }
         if (stage_b_lds) {
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_def *off_b = nir_iadd_imm(&b, nir_iadd(&b, stage_off, b_lds_read_base[rn]),
                                             static_cast<int>(kk * 16u * ab_eb));
               nir_deref_instr *dst_b = nir_build_deref_var(&b, b_frag[rn]);
               nir_deref_instr *src_b = nir_build_deref_cast(&b, off_b, nir_var_mem_shared,
                                                             glsl_scalar_type(ab_elem), ab_eb);
               nir_cmat_load(&b, &dst_b->def, &src_b->def,
                             nir_imm_int(&b, static_cast<int>(kLdsAStrideElems)),
                             .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
            }
         } else {
            nir_def *b_kk_off = (kk == 0u)
                                    ? b_blk_off
                                    : nir_iadd(&b, b_blk_off, nir_imul_imm(&b, b_kstep_bytes, static_cast<int>(kk)));
            nir_def *b_kk_off64 = nir_u2u64(&b, b_kk_off);
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_def *b_va = nir_iadd(&b, b_tile_va[rn], b_kk_off64);
               nir_deref_instr *dst_b = nir_build_deref_var(&b, b_frag[rn]);
               nir_deref_instr *src_b = nir_build_deref_cast(&b, b_va, nir_var_mem_global,
                                                             glsl_scalar_type(ab_elem), ab_eb);
               nir_cmat_load(&b, &dst_b->def, &src_b->def, ldb_u,
                             .matrix_layout = b_layout);
            }
         }
         for (uint32_t rm = 0; rm < 2u; ++rm) {
            for (uint32_t rn = 0; rn < 4u; ++rn) {
               nir_deref_instr *da = nir_build_deref_var(&b, a_frag[rm]);
               nir_deref_instr *db = nir_build_deref_var(&b, b_frag[rn]);
               nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
               nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def,
                               .saturate = false,
                               .cmat_signed_mask = static_cast<nir_cmat_signed>(signed_mask));
            }
         }
      };

      auto emit_compute_kblock = [&](nir_def *stage_off, nir_def *b_blk_off) {
         nir_def *a_sb[2] = {};
         nir_def *b_sb[4] = {};
         if (use_xor128_lds) {
            for (uint32_t rm = 0; rm < 2u; ++rm)
               a_sb[rm] = nir_iadd(&b, stage_off, a_lds_read_xor_base[rm]);
            for (uint32_t rn = 0; rn < 4u; ++rn)
               b_sb[rn] = nir_iadd(&b, stage_off, b_lds_read_xor_base[rn]);
         }
         if (use_xor128_lds && (kBkSteps == 4u || kBkSteps == 8u)) {
            /* 2-iteration kk loop (half of kBkSteps per iter) bounds live LDS reads to 48 VGPRs
             * instead of hoisting all 96 VGPRs, cutting register pressure & shuffles. */
            const uint32_t kHalf = kBkSteps / 2u;
            const uint32_t kHalfShift = (kHalf == 4u) ? 2u : 1u;
            nir_variable *kk_var = nir_local_variable_create(b.impl, glsl_uint_type(), "kk_pair");
            nir_store_var(&b, kk_var, nir_imm_int(&b, 0), 1);
            nir_loop *kk_loop = nir_push_loop(&b);
            nir_def *kk_p = nir_load_var(&b, kk_var);
            nir_def *sh_p = nir_ishl_imm(&b, kk_p, static_cast<int>(kXorKkShift + kHalfShift));
            nir_def *a_p[2] = {nir_ixor(&b, a_sb[0], sh_p), nir_ixor(&b, a_sb[1], sh_p)};
            nir_def *b_p[4] = {nir_ixor(&b, b_sb[0], sh_p), nir_ixor(&b, b_sb[1], sh_p),
                               nir_ixor(&b, b_sb[2], sh_p), nir_ixor(&b, b_sb[3], sh_p)};
            for (uint32_t kk = 0; kk < kHalf; ++kk)
               emit_kk_step(stage_off, b_blk_off, kk, a_p, b_p);
            nir_def *kk_nx = nir_iadd_imm(&b, kk_p, 1);
            nir_store_var(&b, kk_var, kk_nx, 1);
            nir_if *kk_done = nir_push_if(&b, nir_uge_imm(&b, kk_nx, 2u));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, kk_done);
            nir_pop_loop(&b, kk_loop);
         } else {
            for (uint32_t kk = 0; kk < kBkSteps; ++kk)
               emit_kk_step(stage_off, b_blk_off, kk, use_xor128_lds ? a_sb : nullptr,
                            use_xor128_lds ? b_sb : nullptr);
         }
      };

      nir_def *z0 = nir_imm_int(&b, 0);
      nir_variable *k_bytes_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k_bytes");
      nir_variable *b_off_var = nir_local_variable_create(b.impl, glsl_uint_type(), "b_off");
      nir_variable *stage_var = nir_local_variable_create(b.impl, glsl_uint_type(), "stage");
      nir_store_var(&b, k_bytes_var, z0, 1);
      nir_store_var(&b, b_off_var, z0, 1);
      nir_store_var(&b, stage_var, z0, 1);

      /* Full double-buffered BK-block fast path (zero tail checks inside the hot loop). */
      nir_if *has_main = nir_push_if(&b, nir_ine_imm(&b, K_main_bytes, 0));
      {
         nir_def *proA[4] = {};
         nir_def *proB[4] = {};
         for (uint32_t it = 0; it < kLdsIters; ++it)
            proA[it] = nir_load_global(&b, 4, 32, nir_iadd(&b, bufA, nir_u2u64(&b, a_byte_off[it])),
                                       .access = ro_acc, .align_mul = 16);
         if (stage_b_lds) {
            for (uint32_t it = 0; it < kLdsIters; ++it)
               proB[it] = load_b_tile_16b(nir_iadd(&b, bufB, nir_u2u64(&b, b_byte_off[it])));
         }
         for (uint32_t it = 0; it < kLdsIters; ++it)
            store_shared_16b(proA[it], a_lds_off[it]);
         if (stage_b_lds) {
            for (uint32_t it = 0; it < kLdsIters; ++it)
               store_shared_16b(proB[it], b_lds_off[it]);
         }
         meta_emit_wg_shared_barrier(b);

         nir_if *has_multi = nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, static_cast<int>(kBkBytes)), K_main_bytes));
         nir_loop *k_loop = nir_push_loop(&b);
         {
            nir_def *k_cur = nir_load_var(&b, k_bytes_var);
            nir_def *b_cur = nir_load_var(&b, b_off_var);
            nir_def *st_cur = nir_load_var(&b, stage_var);
            nir_def *k_next = nir_iadd_imm(&b, k_cur, static_cast<int>(kBkBytes));
            nir_def *k_next64 = nir_u2u64(&b, k_next);
            nir_def *b_next = nir_iadd(&b, b_cur, b_kblk_bytes);
            nir_def *b_next64 = nir_u2u64(&b, b_next);
            nir_def *st_next = nir_ixor(&b, st_cur, nir_imm_int(&b, static_cast<int>(kLdsAPlaneBytes)));

            /* 1. Prefetch next K-block using uniform SGPR base pointers + 32-bit VGPR offsets. */
            nir_def *bufA_k = nir_iadd(&b, bufA, k_next64);
            nir_def *bufB_k = nir_iadd(&b, bufB, stage_b_tr_nn ? b_next64 : k_next64);
            nir_def *prefA[4] = {};
            nir_def *prefB[4] = {};
            for (uint32_t it = 0; it < kLdsIters; ++it)
               prefA[it] = nir_load_global(&b, 4, 32, nir_iadd(&b, bufA_k, nir_u2u64(&b, a_byte_off[it])),
                                           .access = ro_acc, .align_mul = 16);
            if (stage_b_lds) {
               for (uint32_t it = 0; it < kLdsIters; ++it)
                  prefB[it] = load_b_tile_16b(nir_iadd(&b, bufB_k, nir_u2u64(&b, b_byte_off[it])));
            }

            /* 2. Compute current K-block (32 or 64 v_wmma ops hiding prefetch latency). */
            emit_compute_kblock(st_cur, b_cur);

            /* 3. Drain prefetched tiles into alternate LDS plane + single workgroup barrier. */
            for (uint32_t it = 0; it < kLdsIters; ++it)
               store_shared_16b(prefA[it], nir_iadd(&b, st_next, a_lds_off[it]));
            if (stage_b_lds) {
               for (uint32_t it = 0; it < kLdsIters; ++it)
                  store_shared_16b(prefB[it], nir_iadd(&b, st_next, b_lds_off[it]));
            }
            meta_emit_wg_shared_barrier(b);

            nir_store_var(&b, k_bytes_var, k_next, 1);
            nir_store_var(&b, b_off_var, b_next, 1);
            nir_store_var(&b, stage_var, st_next, 1);

            nir_if *k_done = nir_push_if(&b, nir_uge(&b, nir_iadd_imm(&b, k_next, static_cast<int>(kBkBytes)), K_main_bytes));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, k_done);
         }
         nir_pop_loop(&b, k_loop);
         nir_pop_if(&b, has_multi);

         /* Final full K-block (no extra global A load). */
         emit_compute_kblock(nir_load_var(&b, stage_var), nir_load_var(&b, b_off_var));
      }
      nir_pop_if(&b, has_main);

      /* Optional K%32 tail slab when K is not a multiple of BK (zero overhead when K_tail_bytes == 0). */
      nir_if *has_tail = nir_push_if(&b, nir_ine_imm(&b, K_tail_bytes, 0));
      {
         meta_emit_wg_shared_barrier(b);
         nir_def *bufA_tail = nir_iadd(&b, bufA, nir_u2u64(&b, K_main_bytes));
         nir_def *b_tail_off = (stage_b_lds && !stage_b_tr_nn) ? K_main_bytes : nir_imul(&b, K_main_bytes, ldb_u);
         nir_def *bufB_tail = nir_iadd(&b, bufB, nir_u2u64(&b, stage_b_tr_nn ? b_tail_off : K_main_bytes));
         for (uint32_t it = 0; it < kLdsIters; ++it) {
            nir_if *a_ok = nir_push_if(&b, nir_ult(&b, a_c_bytes[it], K_tail_bytes));
            nir_def *tv = nir_load_global(&b, 4, 32, nir_iadd(&b, bufA_tail, nir_u2u64(&b, a_byte_off[it])),
                                          .access = ro_acc, .align_mul = 16);
            store_shared_16b(tv, a_lds_off[it]);
            nir_pop_if(&b, a_ok);
            if (stage_b_lds) {
               nir_if *b_ok = nir_push_if(&b, nir_ult(&b, b_c_bytes[it], K_tail_bytes));
               nir_def *tb = load_b_tile_16b(nir_iadd(&b, bufB_tail, nir_u2u64(&b, b_byte_off[it])));
               store_shared_16b(tb, b_lds_off[it]);
               nir_pop_if(&b, b_ok);
            }
         }
         meta_emit_wg_shared_barrier(b);
         /* K % 32 == 0 guarantees at least 32 elems (2 steps for 2B, 2..6 steps for 1B xor128). */
         emit_kk_step(z0, b_tail_off, 0u, nullptr, nullptr);
         emit_kk_step(z0, b_tail_off, 1u, nullptr, nullptr);
         if (ab_eb == 1u) {
            nir_if *t64 = nir_push_if(&b, nir_uge_imm(&b, K_tail_bytes, 64u));
            emit_kk_step(z0, b_tail_off, 2u, nullptr, nullptr);
            emit_kk_step(z0, b_tail_off, 3u, nullptr, nullptr);
            nir_pop_if(&b, t64);
            if (kBkSteps > 4u) {
               nir_if *t96 = nir_push_if(&b, nir_uge_imm(&b, K_tail_bytes, 96u));
               emit_kk_step(z0, b_tail_off, 4u, nullptr, nullptr);
               emit_kk_step(z0, b_tail_off, 5u, nullptr, nullptr);
               nir_pop_if(&b, t96);
            }
         }
      }
      nir_pop_if(&b, has_tail);

      /* Epilogue: barrier once to reuse shA (8 waves x 1024 B = 8 KiB, or 512 B for acc16) + vectorized stores! */
      meta_emit_wg_shared_barrier(b);
      const uint32_t ep_shift = use_acc16 ? 1u : 2u; /* 2B (acc16) or 4B (acc32) */
      nir_def *sg_out_byte = nir_ishl_imm(&b, sg, use_acc16 ? 9u : 10u);
      nir_def *ep_row = nir_ushr_imm(&b, lane, 1u);     /* 0..15 */
      nir_def *ep_col = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1u), 3u); /* 0 or 8 */
      nir_def *lds_row_byte = nir_iadd(&b, sg_out_byte,
                                       nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, ep_row, 4u), ep_col), ep_shift));
      nir_def *c_st_col = nir_iand_imm(&b, lane, 15u);
      nir_def *c_st_row0 = nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4u), 3u);
      nir_def *c_st_base = nir_iadd(&b, sg_out_byte,
                                    nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, c_st_row0, 4u), c_st_col), ep_shift));

      for (uint32_t rm = 0; rm < 2u; ++rm) {
         nir_def *gm = nir_iadd(&b, tile_m_base,
                                nir_iadd(&b, nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u)), ep_row));
         nir_def *d_row_base = nir_iadd(&b, d_batch, nir_imul(&b, gm, ldd_u));
         for (uint32_t rn = 0; rn < 4u; ++rn) {
            if (use_xor128_lds) {
               nir_def *av = nir_load_var(&b, acc_vec[rm][rn]);
               const uint32_t ei_stride = use_acc16 ? 32u : 64u;
               const uint32_t st_align = use_acc16 ? 2u : 4u;
               for (uint32_t ei = 0; ei < 8u; ++ei) {
                  nir_store_shared(&b, nir_channel(&b, av, ei),
                                   nir_iadd_imm(&b, c_st_base, static_cast<int>(ei * ei_stride)),
                                   .write_mask = 1, .align_mul = st_align);
               }
            } else {
               nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
               nir_deref_instr *dst_lds = nir_build_deref_cast(&b, sg_out_byte, nir_var_mem_shared,
                                                               glsl_scalar_type(acc_elem), 4u);
               nir_cmat_store(&b, &dst_lds->def, &dc->def, nir_imm_int(&b, 16),
                              .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
            }
            meta_emit_sg_shared_barrier(b);

            nir_def *gn0 = nir_iadd(&b, tile_n_base,
                                    nir_iadd(&b, nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u)), ep_col));
            nir_def *d_el0 = nir_iadd(&b, d_row_base, gn0);
            nir_def *d_va0 = nir_iadd(&b, bufD, nir_u2u64(&b, nir_imul_imm(&b, d_el0, static_cast<int>(out_eb))));
            if (use_acc16) {
               nir_def *packed4 = nir_load_shared(&b, 4, 32, lds_row_byte, .align_mul = 16);
               nir_store_global(&b, packed4, d_va0, .write_mask = 0xF, .align_mul = 16);
               meta_emit_sg_shared_barrier(b);
               continue;
            }
            nir_def *v0 = nir_load_shared(&b, 4, 32, lds_row_byte, .align_mul = 16);
            nir_def *v1 = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, lds_row_byte, 16), .align_mul = 16);

            if (key.has_bias && bufBias && acc_elem == GLSL_TYPE_FLOAT) {
               nir_def *b0 = nir_load_ssbo(&b, 4, 32, bufBias, nir_ishl_imm(&b, gn0, 2u),
                                           .access = ro_acc, .align_mul = 16);
               nir_def *b1 = nir_load_ssbo(&b, 4, 32, bufBias, nir_ishl_imm(&b, nir_iadd_imm(&b, gn0, 4), 2u),
                                           .access = ro_acc, .align_mul = 16);
               v0 = nir_fadd(&b, v0, b0);
               v1 = nir_fadd(&b, v1, b1);
            }
            if (key.apply_relu && acc_elem == GLSL_TYPE_FLOAT) {
               nir_def *z4 = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
               v0 = nir_fmax(&b, v0, z4);
               v1 = nir_fmax(&b, v1, z4);
            }

            if (out_eb == 4u) {
               nir_store_global(&b, v0, d_va0, .write_mask = 0xF, .align_mul = 16);
               nir_store_global(&b, v1, nir_iadd_imm(&b, d_va0, 16), .write_mask = 0xF, .align_mul = 16);
            } else {
               nir_def *c0 = (key.dtype == GM_WMMA_DTYPE_BF16) ? nir_f2bf(&b, v0) : nir_f2f16(&b, v0);
               nir_def *c1 = (key.dtype == GM_WMMA_DTYPE_BF16) ? nir_f2bf(&b, v1) : nir_f2f16(&b, v1);
               nir_def *p0_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c0, 0), nir_channel(&b, c0, 1));
               nir_def *p1_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c0, 2), nir_channel(&b, c0, 3));
               nir_def *p2_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c1, 0), nir_channel(&b, c1, 1));
               nir_def *p3_32 = nir_pack_32_2x16_split(&b, nir_channel(&b, c1, 2), nir_channel(&b, c1, 3));
               nir_def *packed4 = nir_vec4(&b, p0_32, p1_32, p2_32, p3_32);
               nir_store_global(&b, packed4, d_va0, .write_mask = 0xF, .align_mul = 16);
            }
            meta_emit_sg_shared_barrier(b);
         }
      }
      return b.shader;
   }

   /* Bank-conflict-free LDS layout:
    *   shA:   64 rows x lds_a_stride elems (stride 40 for 2B, 48 for 1B -> 16B aligned!)
    *   shB:   if trans_b && aligned: 64 N-rows x lds_bt_stride K-cols (col-major B)
    *          else: 32 K-rows x lds_b_stride N-cols (row-major B)
    *   shOut: 4 subgroups x 256 elems x 4B = 4096 B */
   const bool fast_bt_colmajor = key.aligned_64x64x32 && key.trans_b;
   const uint32_t kLdsAStride = (ab_eb == 1u) ? 48u : 40u;
   const uint32_t kLdsBStride = fast_bt_colmajor ? kLdsAStride : ((ab_eb == 1u) ? 80u : 72u);
   const uint32_t shA_bytes = 64u * kLdsAStride * ab_eb;
   const uint32_t shB_off = (shA_bytes + 63u) & ~63u;
   const uint32_t shB_rows = fast_bt_colmajor ? 64u : 32u;
   const uint32_t shB_bytes = shB_rows * kLdsBStride * ab_eb;
   const uint32_t shOut_off = (shB_off + shB_bytes + 63u) & ~63u;
   const uint32_t total_lds = shOut_off + 4u * 256u * 4u;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_mlx_gemm_wmma_64x64");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.shared_size = total_lds;
   b.shader->info.num_ssbos = key.has_bias ? 5 : 4;

   nir_def *bufA = meta_slot_base_va(b, 0u);
   nir_def *bufB = meta_slot_base_va(b, 1u);
   nir_def *bufD = meta_slot_base_va(b, 2u);
   nir_def *pc = meta_slot_handle(b, 3u);
   nir_def *bufBias = key.has_bias ? meta_slot_handle(b, 4u) : nullptr;

   nir_def *M = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *N = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *K = meta_load_ssbo_u32(b, pc, 8u);
   nir_def *lda = meta_load_ssbo_u32(b, pc, 12u);
   nir_def *ldb = meta_load_ssbo_u32(b, pc, 16u);
   nir_def *ldd = meta_load_ssbo_u32(b, pc, 20u);
   nir_def *a_base = meta_load_ssbo_u32(b, pc, 24u);
   nir_def *b_base = meta_load_ssbo_u32(b, pc, 28u);
   nir_def *d_base = meta_load_ssbo_u32(b, pc, 32u);
   nir_def *bstr_a = meta_load_ssbo_u32(b, pc, 36u);
   nir_def *bstr_b = meta_load_ssbo_u32(b, pc, 40u);
   nir_def *bstr_d = meta_load_ssbo_u32(b, pc, 44u);

   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *tile_n_base = nir_ishl_imm(&b, nir_channel(&b, wg, 0), 6u); /* wg.x * 64 */
   nir_def *tile_m_base = nir_ishl_imm(&b, nir_channel(&b, wg, 1), 6u); /* wg.y * 64 */
   nir_def *batch = nir_channel(&b, wg, 2);

   nir_def *a_batch = nir_iadd(&b, a_base, nir_imul(&b, batch, bstr_a));
   nir_def *b_batch = nir_iadd(&b, b_base, nir_imul(&b, batch, bstr_b));
   nir_def *d_batch = nir_iadd(&b, d_base, nir_imul(&b, batch, bstr_d));

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *sg = nir_ushr_imm(&b, tid, 5u);
   nir_def *lane = nir_iand_imm(&b, tid, 31u);
   nir_def *sg_m = nir_ishl_imm(&b, nir_ushr_imm(&b, sg, 1u), 5u); /* (sg/2)*32 */
   nir_def *sg_n = nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1u), 5u); /* (sg%2)*32 */

   struct glsl_cmat_description da_desc{};
   da_desc.rows = 16; da_desc.cols = 16; da_desc.element_type = static_cast<uint16_t>(ab_elem);
   da_desc.scope = SCOPE_SUBGROUP; da_desc.use = GLSL_CMAT_USE_A;
   struct glsl_cmat_description db_desc{};
   db_desc.rows = 16; db_desc.cols = 16; db_desc.element_type = static_cast<uint16_t>(ab_elem);
   db_desc.scope = SCOPE_SUBGROUP; db_desc.use = GLSL_CMAT_USE_B;
   struct glsl_cmat_description dc_desc{};
   dc_desc.rows = 16; dc_desc.cols = 16; dc_desc.element_type = static_cast<uint16_t>(acc_elem);
   dc_desc.scope = SCOPE_SUBGROUP; dc_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

   nir_variable *acc[2][2];
   for (int rm = 0; rm < 2; ++rm) {
      for (int rn = 0; rn < 2; ++rn) {
         acc[rm][rn] = nir_local_variable_create(b.impl, glsl_cmat_type(&dc_desc), "acc");
         nir_deref_instr *ad = nir_build_deref_var(&b, acc[rm][rn]);
         nir_cmat_construct(&b, &ad->def, nir_imm_zero(&b, 1, 32));
      }
   }

   nir_variable *k0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k0");
   nir_store_var(&b, k0_var, nir_imm_int(&b, 0), 1);

   nir_loop *k_loop = nir_push_loop(&b);
   nir_def *k0 = nir_load_var(&b, k0_var);
   nir_if *k_done = nir_push_if(&b, nir_uge(&b, k0, K));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, k_done);

   /* 1. Cooperatively load shA[64][32] (2048 elems / 128 threads = 16 elems/thread). */
   if (key.aligned_64x64x32 && !key.trans_a && ab_eb == 2u) {
      /* Fast vectorized 2B path: 128 threads x 2 x uvec4 (8x16-bit = 16B) = 2048 elements! */
      for (uint32_t it = 0; it < 2u; ++it) {
         nir_def *vec_idx = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, vec_idx, 2u);            /* 0..63 */
         nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, vec_idx, 3u), 3u); /* 0,8,16,24 */
         nir_def *gm = nir_iadd(&b, tile_m_base, r);
         nir_def *gk = nir_iadd(&b, k0, c);
         nir_def *a_el = nir_iadd(&b, a_batch, nir_iadd(&b, nir_imul(&b, gm, lda), gk));
         nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufA, nir_ishl_imm(&b, a_el, 1u),
                                     .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                     .align_mul = 16);
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsAStride)), c);
         nir_store_shared(&b, v4, nir_ishl_imm(&b, lds_el, 1u), .write_mask = 0xF, .align_mul = 16);
      }
   } else if (key.aligned_64x64x32 && !key.trans_a && ab_eb == 1u) {
      /* Fast vectorized 1B path (INT8/UINT8/FP8): 128 threads x 1 x uvec4 (16B) = 2048 elements! */
      nir_def *r = nir_ushr_imm(&b, tid, 1u);             /* 0..63 */
      nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1u), 4u); /* 0 or 16 */
      nir_def *gm = nir_iadd(&b, tile_m_base, r);
      nir_def *gk = nir_iadd(&b, k0, c);
      nir_def *a_el = nir_iadd(&b, a_batch, nir_iadd(&b, nir_imul(&b, gm, lda), gk));
      nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufA, a_el,
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsAStride)), c);
      nir_store_shared(&b, v4, lds_el, .write_mask = 0xF, .align_mul = 16);
   } else {
      for (uint32_t it = 0; it < 16u; ++it) {
         nir_def *el = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, el, 5u);   /* 0..63 */
         nir_def *c = nir_iand_imm(&b, el, 31u);  /* 0..31 */
         nir_def *gm = nir_iadd(&b, tile_m_base, r);
         nir_def *gk = nir_iadd(&b, k0, c);
         nir_def *val = nullptr;
         if (key.aligned_64x64x32) {
            nir_def *idx_el = key.trans_a
                                  ? nir_iadd(&b, nir_imul(&b, gk, lda), gm)
                                  : nir_iadd(&b, nir_imul(&b, gm, lda), gk);
            val = nir_load_ssbo(&b, 1, ab_bits, bufA,
                                nir_imul_imm(&b, nir_iadd(&b, a_batch, idx_el), static_cast<int>(ab_eb)),
                                .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                .align_mul = ab_eb);
         } else {
            nir_def *ok = nir_iand(&b, nir_ult(&b, gm, M), nir_ult(&b, gk, K));
            nir_if *aif = nir_push_if(&b, ok);
            nir_def *idx_el = key.trans_a
                                  ? nir_iadd(&b, nir_imul(&b, gk, lda), gm)
                                  : nir_iadd(&b, nir_imul(&b, gm, lda), gk);
            nir_def *lv = nir_load_ssbo(&b, 1, ab_bits, bufA,
                                        nir_imul_imm(&b, nir_iadd(&b, a_batch, idx_el), static_cast<int>(ab_eb)),
                                        .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                        .align_mul = ab_eb);
            nir_push_else(&b, aif);
            nir_def *zv = nir_imm_zero(&b, 1, ab_bits);
            nir_pop_if(&b, aif);
            val = nir_if_phi(&b, lv, zv);
         }
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsAStride)), c);
         nir_store_shared(&b, val, nir_imul_imm(&b, lds_el, static_cast<int>(ab_eb)),
                          .write_mask = 1, .align_mul = ab_eb);
      }
   }

   /* 2. Cooperatively load shB (2048 elems / 128 threads = 16 elems/thread). */
   if (fast_bt_colmajor && ab_eb == 2u) {
      /* Fast vectorized NT (B is [N,K] row-major -> shB[64 N][32 K] read as col-major WMMA B!). */
      for (uint32_t it = 0; it < 2u; ++it) {
         nir_def *vec_idx = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, vec_idx, 2u);            /* 0..63 (N) */
         nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, vec_idx, 3u), 3u); /* 0,8,16,24 (K) */
         nir_def *gn = nir_iadd(&b, tile_n_base, r);
         nir_def *gk = nir_iadd(&b, k0, c);
         nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gn, ldb), gk));
         nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, nir_ishl_imm(&b, b_el, 1u),
                                     .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                     .align_mul = 16);
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
         nir_store_shared(&b, v4, nir_iadd_imm(&b, nir_ishl_imm(&b, lds_el, 1u), static_cast<int>(shB_off)),
                          .write_mask = 0xF, .align_mul = 16);
      }
   } else if (fast_bt_colmajor && ab_eb == 1u) {
      nir_def *r = nir_ushr_imm(&b, tid, 1u);             /* 0..63 (N) */
      nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 1u), 4u); /* 0 or 16 (K) */
      nir_def *gn = nir_iadd(&b, tile_n_base, r);
      nir_def *gk = nir_iadd(&b, k0, c);
      nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gn, ldb), gk));
      nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, b_el,
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
      nir_store_shared(&b, v4, nir_iadd_imm(&b, lds_el, static_cast<int>(shB_off)),
                       .write_mask = 0xF, .align_mul = 16);
   } else if (key.aligned_64x64x32 && !key.trans_b && ab_eb == 2u) {
      for (uint32_t it = 0; it < 2u; ++it) {
         nir_def *vec_idx = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, vec_idx, 3u);            /* 0..31 */
         nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, vec_idx, 7u), 3u); /* 0,8..56 */
         nir_def *gk = nir_iadd(&b, k0, r);
         nir_def *gn = nir_iadd(&b, tile_n_base, c);
         nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gk, ldb), gn));
         nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, nir_ishl_imm(&b, b_el, 1u),
                                     .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                     .align_mul = 16);
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
         nir_store_shared(&b, v4, nir_iadd_imm(&b, nir_ishl_imm(&b, lds_el, 1u), static_cast<int>(shB_off)),
                          .write_mask = 0xF, .align_mul = 16);
      }
   } else if (key.aligned_64x64x32 && !key.trans_b && ab_eb == 1u) {
      nir_def *r = nir_ushr_imm(&b, tid, 2u);             /* 0..31 (K) */
      nir_def *c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 3u), 4u); /* 0,16,32,48 (N) */
      nir_def *gk = nir_iadd(&b, k0, r);
      nir_def *gn = nir_iadd(&b, tile_n_base, c);
      nir_def *b_el = nir_iadd(&b, b_batch, nir_iadd(&b, nir_imul(&b, gk, ldb), gn));
      nir_def *v4 = nir_load_ssbo(&b, 4, 32, bufB, b_el,
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
      nir_store_shared(&b, v4, nir_iadd_imm(&b, lds_el, static_cast<int>(shB_off)),
                       .write_mask = 0xF, .align_mul = 16);
   } else {
      for (uint32_t it = 0; it < 16u; ++it) {
         nir_def *el = nir_iadd_imm(&b, tid, static_cast<int>(it * 128u));
         nir_def *r = nir_ushr_imm(&b, el, 6u);   /* 0..31 */
         nir_def *c = nir_iand_imm(&b, el, 63u);  /* 0..63 */
         nir_def *gk = nir_iadd(&b, k0, r);
         nir_def *gn = nir_iadd(&b, tile_n_base, c);
         nir_def *val = nullptr;
         if (key.aligned_64x64x32) {
            nir_def *idx_el = key.trans_b
                                  ? nir_iadd(&b, nir_imul(&b, gn, ldb), gk)
                                  : nir_iadd(&b, nir_imul(&b, gk, ldb), gn);
            val = nir_load_ssbo(&b, 1, ab_bits, bufB,
                                nir_imul_imm(&b, nir_iadd(&b, b_batch, idx_el), static_cast<int>(ab_eb)),
                                .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                .align_mul = ab_eb);
         } else {
            nir_def *ok = nir_iand(&b, nir_ult(&b, gk, K), nir_ult(&b, gn, N));
            nir_if *bif = nir_push_if(&b, ok);
            nir_def *idx_el = key.trans_b
                                  ? nir_iadd(&b, nir_imul(&b, gn, ldb), gk)
                                  : nir_iadd(&b, nir_imul(&b, gk, ldb), gn);
            nir_def *lv = nir_load_ssbo(&b, 1, ab_bits, bufB,
                                        nir_imul_imm(&b, nir_iadd(&b, b_batch, idx_el), static_cast<int>(ab_eb)),
                                        .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                        .align_mul = ab_eb);
            nir_push_else(&b, bif);
            nir_def *zv = nir_imm_zero(&b, 1, ab_bits);
            nir_pop_if(&b, bif);
            val = nir_if_phi(&b, lv, zv);
         }
         nir_def *lds_el = nir_iadd(&b, nir_imul_imm(&b, r, static_cast<int>(kLdsBStride)), c);
         nir_store_shared(&b, val,
                          nir_iadd_imm(&b, nir_imul_imm(&b, lds_el, static_cast<int>(ab_eb)), static_cast<int>(shB_off)),
                          .write_mask = 1, .align_mul = ab_eb);
      }
   }

   meta_emit_wg_shared_barrier(b);

   /* 3. Two 16-element K-steps x 2x2 WMMA tiles = 8 native GFX12 v_wmma ops per K-tile! */
   nir_variable *a_frag[2] = {
       nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a0"),
       nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "a1"),
   };
   nir_variable *b_frag[2] = {
       nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b0"),
       nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "b1"),
   };

   for (uint32_t kk = 0; kk < 32u; kk += 16u) {
      for (uint32_t rm = 0; rm < 2u; ++rm) {
         nir_def *row_a = nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u));
         nir_def *off_a = nir_imul_imm(&b, nir_iadd_imm(&b, nir_imul_imm(&b, row_a, static_cast<int>(kLdsAStride)),
                                                        static_cast<int>(kk)),
                                       static_cast<int>(ab_eb));
         nir_deref_instr *dst_a = nir_build_deref_var(&b, a_frag[rm]);
         nir_deref_instr *src_a = nir_build_deref_cast(&b, off_a, nir_var_mem_shared,
                                                       glsl_scalar_type(ab_elem), ab_eb);
         nir_cmat_load(&b, &dst_a->def, &src_a->def, nir_imm_int(&b, static_cast<int>(kLdsAStride)),
                       .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }
      for (uint32_t rn = 0; rn < 2u; ++rn) {
         nir_def *col_b = nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u));
         nir_def *b_lds_el = fast_bt_colmajor
                                 ? nir_iadd_imm(&b, nir_imul_imm(&b, col_b, static_cast<int>(kLdsBStride)),
                                                static_cast<int>(kk))
                                 : nir_iadd(&b, nir_imm_int(&b, static_cast<int>(kk * kLdsBStride)), col_b);
         nir_def *off_b = nir_iadd_imm(&b, nir_imul_imm(&b, b_lds_el, static_cast<int>(ab_eb)),
                                       static_cast<int>(shB_off));
         nir_deref_instr *dst_b = nir_build_deref_var(&b, b_frag[rn]);
         nir_deref_instr *src_b = nir_build_deref_cast(&b, off_b, nir_var_mem_shared,
                                                       glsl_scalar_type(ab_elem), ab_eb);
         nir_cmat_load(&b, &dst_b->def, &src_b->def, nir_imm_int(&b, static_cast<int>(kLdsBStride)),
                       .matrix_layout = fast_bt_colmajor ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                                                         : GLSL_MATRIX_LAYOUT_ROW_MAJOR);
      }
      for (uint32_t rm = 0; rm < 2u; ++rm) {
         for (uint32_t rn = 0; rn < 2u; ++rn) {
            nir_deref_instr *da = nir_build_deref_var(&b, a_frag[rm]);
            nir_deref_instr *db = nir_build_deref_var(&b, b_frag[rn]);
            nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
            nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def,
                            .saturate = false,
                            .cmat_signed_mask = static_cast<nir_cmat_signed>(signed_mask));
         }
      }
   }

   meta_emit_wg_shared_barrier(b);
   nir_store_var(&b, k0_var, nir_iadd_imm(&b, k0, 32), 1);
   nir_pop_loop(&b, k_loop);

   /* 4. Epilogue: store each 16x16 accumulator through subgroup-private shOut[sg*256] to bufD. */
   nir_def *sg_out_byte = nir_iadd_imm(&b, nir_ishl_imm(&b, sg, 10u), static_cast<int>(shOut_off));
   for (uint32_t rm = 0; rm < 2u; ++rm) {
      for (uint32_t rn = 0; rn < 2u; ++rn) {
         nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
         nir_deref_instr *dst_lds = nir_build_deref_cast(&b, sg_out_byte, nir_var_mem_shared,
                                                         glsl_scalar_type(acc_elem), 4u);
         nir_cmat_store(&b, &dst_lds->def, &dc->def, nir_imm_int(&b, 16),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         meta_emit_sg_shared_barrier(b);

         nir_def *base_m = nir_iadd(&b, tile_m_base, nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u)));
         nir_def *base_n = nir_iadd(&b, tile_n_base, nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u)));
         for (uint32_t it = 0; it < 8u; ++it) {
            nir_def *e = nir_iadd_imm(&b, lane, static_cast<int>(it * 32u));
            nir_def *lr = nir_ushr_imm(&b, e, 4u);
            nir_def *lc = nir_iand_imm(&b, e, 15u);
            nir_def *gm = nir_iadd(&b, base_m, lr);
            nir_def *gn = nir_iadd(&b, base_n, lc);
            nir_def *raw = nir_load_shared(&b, 1, 32, nir_iadd(&b, sg_out_byte, nir_ishl_imm(&b, e, 2u)),
                                           .align_mul = 4);
            auto emit_store = [&]() {
               nir_def *acc_v = raw;
               if (key.has_bias && bufBias && acc_elem == GLSL_TYPE_FLOAT) {
                  nir_def *bv = nir_load_ssbo(&b, 1, 32, bufBias, nir_ishl_imm(&b, gn, 2u),
                                              .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                              .align_mul = 4);
                  acc_v = nir_fadd(&b, acc_v, bv);
               }
               if (key.apply_relu && acc_elem == GLSL_TYPE_FLOAT) {
                  acc_v = nir_fmax(&b, acc_v, nir_imm_float(&b, 0.0f));
               }
               nir_def *out_val = acc_v;
               if (out_eb == 2u) {
                  out_val = (key.dtype == GM_WMMA_DTYPE_BF16) ? nir_f2bf(&b, acc_v) : nir_f2f16(&b, acc_v);
               }
               nir_def *d_el = nir_iadd(&b, d_batch, nir_iadd(&b, nir_imul(&b, gm, ldd), gn));
               nir_store_ssbo(&b, out_val, bufD, nir_imul_imm(&b, d_el, static_cast<int>(out_eb)),
                              .write_mask = 1, .align_mul = out_eb);
            };
            if (key.aligned_64x64x32) {
               emit_store();
            } else {
               nir_if *dif = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gm, M), nir_ult(&b, gn, N)));
               emit_store();
               nir_pop_if(&b, dif);
            }
         }
         meta_emit_sg_shared_barrier(b);
      }
   }
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_mlx_gemm_wmma(enum radeon_family family,
                              const gm_mlx_wmma_nir_key &key,
                              const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }
   nir_shader *nir = gm_meta_build_mlx_gemm_wmma_nir(&nir_opts, key);
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.requires_simdgroup_32 = (key.dtype != GM_WMMA_DTYPE_FP32);
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   ralloc_free(nir);
   return res;
}

nir_shader *
gm_meta_build_mlfg_wmma_block_nir(const nir_shader_compiler_options *nir_opts, bool fp8_weights)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  fp8_weights ? "gm_meta_mlfg_wmma_fp8"
                                                              : "gm_meta_mlfg_wmma_f16");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.shared_size = 2048u; /* shA(512B) + shB(512B) + shOut(1024B) */
   b.shader->info.num_ssbos = 5;

   nir_def *inFeat = meta_slot_handle(b, 0u);
   nir_def *weights = meta_slot_handle(b, 1u);
   nir_def *biasBuf = meta_slot_handle(b, 2u);
   nir_def *outFeat = meta_slot_handle(b, 3u);
   nir_def *pc = meta_slot_handle(b, 4u);

   nir_def *num_tiles = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *wt_off = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *bias_off = meta_load_ssbo_u32(b, pc, 8u);
   nir_def *layer_flags = meta_load_ssbo_u32(b, pc, 12u);
   nir_def *dequant_scale = meta_load_ssbo_u32(b, pc, 20u);

   nir_def *tile = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_if *valid = nir_push_if(&b, nir_ult(&b, tile, num_tiles));

   nir_def *base_el = nir_ishl_imm(&b, tile, 8u); /* tile * 256 */
   /* Load 256 FP16 activations into LDS @ 0 and 256 weights into LDS @ 512. */
   for (uint32_t it = 0; it < 8u; ++it) {
      nir_def *e = nir_iadd_imm(&b, lane, static_cast<int>(it * 32u));
      nir_def *a16 = nir_load_ssbo(&b, 1, 16, inFeat, nir_ishl_imm(&b, nir_iadd(&b, base_el, e), 1u),
                                   .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                   .align_mul = 2);
      nir_store_shared(&b, a16, nir_ishl_imm(&b, e, 1u), .write_mask = 1, .align_mul = 2);

      nir_def *w_idx = nir_iadd(&b, wt_off, e);
      nir_def *w16 = nullptr;
      if (fp8_weights) {
         nir_def *wu8 = nir_load_ssbo(&b, 1, 8, weights, w_idx,
                                      .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                      .align_mul = 1);
         nir_def *wf = nir_fmul(&b, nir_i2f32(&b, nir_i2i32(&b, wu8)), dequant_scale);
         w16 = nir_f2f16(&b, wf);
      } else {
         w16 = nir_load_ssbo(&b, 1, 16, weights, nir_ishl_imm(&b, w_idx, 1u),
                             .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                             .align_mul = 2);
      }
      nir_store_shared(&b, w16, nir_iadd_imm(&b, nir_ishl_imm(&b, e, 1u), 512), .write_mask = 1, .align_mul = 2);
   }
   meta_emit_sg_shared_barrier(b);

   struct glsl_cmat_description da_d{};
   da_d.rows = 16; da_d.cols = 16; da_d.element_type = static_cast<uint16_t>(GLSL_TYPE_FLOAT16);
   da_d.scope = SCOPE_SUBGROUP; da_d.use = GLSL_CMAT_USE_A;
   struct glsl_cmat_description db_d{};
   db_d.rows = 16; db_d.cols = 16; db_d.element_type = static_cast<uint16_t>(GLSL_TYPE_FLOAT16);
   db_d.scope = SCOPE_SUBGROUP; db_d.use = GLSL_CMAT_USE_B;
   struct glsl_cmat_description dc_d{};
   dc_d.rows = 16; dc_d.cols = 16; dc_d.element_type = static_cast<uint16_t>(GLSL_TYPE_FLOAT);
   dc_d.scope = SCOPE_SUBGROUP; dc_d.use = GLSL_CMAT_USE_ACCUMULATOR;
   nir_variable *va = nir_local_variable_create(b.impl, glsl_cmat_type(&da_d), "mlfg_a");
   nir_variable *vb = nir_local_variable_create(b.impl, glsl_cmat_type(&db_d), "mlfg_b");
   nir_variable *vc = nir_local_variable_create(b.impl, glsl_cmat_type(&dc_d), "mlfg_c");
   nir_deref_instr *da = nir_build_deref_var(&b, va);
   nir_deref_instr *db = nir_build_deref_var(&b, vb);
   nir_deref_instr *dc = nir_build_deref_var(&b, vc);
   nir_cmat_construct(&b, &dc->def, nir_imm_float(&b, 0.0f));
   nir_deref_instr *sa = nir_build_deref_cast(&b, nir_imm_int(&b, 0), nir_var_mem_shared, glsl_float16_t_type(), 2u);
   nir_deref_instr *sb = nir_build_deref_cast(&b, nir_imm_int(&b, 512), nir_var_mem_shared, glsl_float16_t_type(), 2u);
   nir_cmat_load(&b, &da->def, &sa->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def, &sb->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def,
                   .saturate = false, .cmat_signed_mask = static_cast<nir_cmat_signed>(0));
   nir_deref_instr *so = nir_build_deref_cast(&b, nir_imm_int(&b, 1024), nir_var_mem_shared, glsl_float_type(), 4u);
   nir_cmat_store(&b, &so->def, &dc->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   meta_emit_sg_shared_barrier(b);

   nir_def *do_relu = nir_ine_imm(&b, nir_iand_imm(&b, layer_flags, 1u), 0);
   nir_def *do_res = nir_ine_imm(&b, nir_iand_imm(&b, layer_flags, 2u), 0);
   for (uint32_t it = 0; it < 8u; ++it) {
      nir_def *e = nir_iadd_imm(&b, lane, static_cast<int>(it * 32u));
      nir_def *col = nir_iand_imm(&b, e, 15u);
      nir_def *v = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, nir_ishl_imm(&b, e, 2u), 1024), .align_mul = 4);
      nir_def *bv = nir_load_ssbo(&b, 1, 32, biasBuf, nir_ishl_imm(&b, nir_iadd(&b, bias_off, col), 2u),
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 4);
      v = nir_fadd(&b, v, bv);
      nir_def *in16 = nir_load_shared(&b, 1, 16, nir_ishl_imm(&b, e, 1u), .align_mul = 2);
      v = nir_bcsel(&b, do_res, nir_fadd(&b, v, nir_f2f32(&b, in16)), v);
      v = nir_bcsel(&b, do_relu, nir_fmax(&b, v, nir_imm_float(&b, 0.0f)), v);
      nir_store_ssbo(&b, nir_f2f16(&b, v), outFeat, nir_ishl_imm(&b, nir_iadd(&b, base_el, e), 1u),
                     .write_mask = 1, .align_mul = 2);
   }
   nir_pop_if(&b, valid);
   return b.shader;
}

nir_shader *
gm_meta_build_spatial_denoise_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_spatial_denoise_5x5");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 4;

   /* Slot 0: params { uint width, height, flags; float luma_sigma; }
    * Slot 1: input RGBA32F linear buffer, Slot 2: guide depth FP32 buffer, Slot 3: output RGBA32F */
   nir_def *pc = meta_slot_handle(b, 0u);
   nir_def *in_col = meta_slot_handle(b, 1u);
   nir_def *in_dep = meta_slot_handle(b, 2u);
   nir_def *out_col = meta_slot_handle(b, 3u);

   nir_def *w = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *h = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *sigma = nir_fmax(&b, meta_load_ssbo_u32(b, pc, 12u), nir_imm_float(&b, 1e-4f));

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_if *ib = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
   nir_def *cidx = nir_iadd(&b, nir_imul(&b, gy, w), gx);
   nir_def *center = nir_load_ssbo(&b, 4, 32, in_col, nir_ishl_imm(&b, cidx, 4u),
                                   .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                   .align_mul = 16);
   nir_def *cdep = nir_load_ssbo(&b, 1, 32, in_dep, nir_ishl_imm(&b, cidx, 2u),
                                 .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                 .align_mul = 4);

   nir_def *acc_rgb = center;
   nir_def *acc_w = nir_imm_float(&b, 1.0f);
   static constexpr int kOffsets[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
   nir_def *w_m1 = nir_iadd_imm(&b, w, -1);
   nir_def *h_m1 = nir_iadd_imm(&b, h, -1);
   for (int k = 0; k < 4; ++k) {
      nir_def *nx = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, gx, kOffsets[k][0]), nir_imm_int(&b, 0)), w_m1);
      nir_def *ny = nir_imin(&b, nir_imax(&b, nir_iadd_imm(&b, gy, kOffsets[k][1]), nir_imm_int(&b, 0)), h_m1);
      nir_def *nidx = nir_iadd(&b, nir_imul(&b, ny, w), nx);
      nir_def *nc = nir_load_ssbo(&b, 4, 32, in_col, nir_ishl_imm(&b, nidx, 4u),
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 16);
      nir_def *nd = nir_load_ssbo(&b, 1, 32, in_dep, nir_ishl_imm(&b, nidx, 2u),
                                  .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                  .align_mul = 4);
      nir_def *dd = nir_fabs(&b, nir_fsub(&b, nd, cdep));
      nir_def *wt = nir_fdiv(&b, nir_imm_float(&b, 0.5f), nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fdiv(&b, dd, sigma)));
      acc_rgb = nir_fadd(&b, acc_rgb, nir_fmul(&b, nc, wt));
      acc_w = nir_fadd(&b, acc_w, wt);
   }
   nir_def *res = nir_fdiv(&b, acc_rgb, acc_w);
   nir_store_ssbo(&b, res, out_col, nir_ishl_imm(&b, cidx, 4u), .write_mask = 0xF, .align_mul = 16);
   nir_pop_if(&b, ib);
   return b.shader;
}

nir_shader *
gm_meta_build_temporal_denoise_nir(const nir_shader_compiler_options *nir_opts)
{
   if (!nir_opts)
      return nullptr;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts,
                                                  "gm_meta_temporal_denoise");
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 4;

   /* Slot 0: params { uint width, height; float alpha; uint reset; }
    * Slot 1: cur RGBA32F, Slot 2: history RGBA32F, Slot 3: out RGBA32F */
   nir_def *pc = meta_slot_handle(b, 0u);
   nir_def *cur_buf = meta_slot_handle(b, 1u);
   nir_def *hist_buf = meta_slot_handle(b, 2u);
   nir_def *out_buf = meta_slot_handle(b, 3u);

   nir_def *w = meta_load_ssbo_u32(b, pc, 0u);
   nir_def *h = meta_load_ssbo_u32(b, pc, 4u);
   nir_def *alpha = nir_fsat(&b, meta_load_ssbo_u32(b, pc, 8u));
   nir_def *reset = nir_ine_imm(&b, meta_load_ssbo_u32(b, pc, 12u), 0);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   nir_if *ib = nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
   nir_def *off = nir_ishl_imm(&b, nir_iadd(&b, nir_imul(&b, gy, w), gx), 4u);
   nir_def *cur = nir_load_ssbo(&b, 4, 32, cur_buf, off,
                                .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                .align_mul = 16);
   nir_def *hist = nir_load_ssbo(&b, 4, 32, hist_buf, off,
                                 .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE),
                                 .align_mul = 16);
   nir_def *eff_a = nir_bcsel(&b, reset, nir_imm_float(&b, 1.0f), alpha);
   nir_def *blended = nir_fadd(&b, nir_fmul(&b, cur, eff_a),
                               nir_fmul(&b, hist, nir_fsub(&b, nir_imm_float(&b, 1.0f), eff_a)));
   nir_store_ssbo(&b, blended, out_buf, off, .write_mask = 0xF, .align_mul = 16);
   nir_pop_if(&b, ib);
   return b.shader;
}

nir_shader *
gm_meta_build_mps_conv2d_wmma_nir(const nir_shader_compiler_options *nir_opts,
                                  bool bfloat16,
                                  uint32_t epilogue_mode)
{
   /* MPS 1x1/im2col Conv2D maps onto our Wave32 16x16x16 cooperative-matrix GEMM layout
    * with real per-channel FP32 bias addition (bit 1) and ReLU clamp (bit 0). */
   gm_mlx_wmma_nir_key key{};
   key.dtype = bfloat16 ? GM_WMMA_DTYPE_BF16 : GM_WMMA_DTYPE_FP16;
   key.aligned_64x64x32 = false;
   key.apply_relu = (epilogue_mode & 1u) != 0u;
   key.has_bias = (epilogue_mode & 2u) != 0u;
   key.output_fp32 = (epilogue_mode & 4u) != 0u;
   nir_shader *s = gm_meta_build_mlx_gemm_wmma_nir(nir_opts, key);
   if (s)
      s->info.name = ralloc_strdup(s, bfloat16 ? "gm_meta_mps_conv2d_bf16" : "gm_meta_mps_conv2d_f16");
   return s;
}

nir_shader *
gm_meta_build_mps_nhwc_conv2d_wmma_nir(const nir_shader_compiler_options *nir_opts,
                                       const gm_mps_nhwc_conv2d_wmma_key &key)
{
   if (!nir_opts || key.conv_path > 2u || key.epilogue > 6u)
      return nullptr;

   /* Bank-conflict-free stride 20 (40 B = 10 banks, 8B-aligned) for BOTH split_bf16 and 1-pass:
    *   - Split: 4 planes x 64 x 20 x 2 B = 10,240 B LDS (12 WGs/WGP on GFX12 128 KiB WGP LDS,
    *     matching <= 120 VGPRs = 12 waves/SIMD on GFX12 Wave32 with zero bank conflicts on all
    *     16x ds_read_b64!).
    *   - 1-pass: 2 planes x 64 x 20 x 2 B = 5,120 B LDS (16 waves/SIMD).
    * Storing B col-major [64 N][kLdsBStride K] eliminates scalar ds_read_u16_d16 in favor of
    * contiguous 64-bit ds_read_b64 matching A. */
   const uint32_t kLdsAStride = 20u;
   const uint32_t kLdsBStride = 20u;
   const uint32_t kShAHiOff = 0u;
   const uint32_t kShABytes = 64u * kLdsAStride * 2u; /* 2560 B */
   const uint32_t kShBHiOff = kShAHiOff + kShABytes;
   const uint32_t kShBBytes = 64u * kLdsBStride * 2u; /* 2560 B */
   const uint32_t kShALoOff = kShBHiOff + kShBBytes;
   const uint32_t kShBLoOff = kShALoOff + kShABytes;
   /* Epilogue shOut (4 waves x 256 f32 = 4096 B) aliases shA/shB at offset 0 after the
    * K-loop's final workgroup barrier, giving 10240 B (split) / 5120 B (1-pass) total LDS. */
   const uint32_t total_lds = key.split_bf16 ? (kShBLoOff + kShBBytes) : (kShBHiOff + kShBBytes);

   char shader_name[64];
   std::snprintf(shader_name, sizeof(shader_name), "gm_meta_mps_nhwc_conv2d_%s_p%u_e%u",
                 key.split_bf16 ? "split" : "bf16", key.conv_path, key.epilogue);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, nir_opts, "%s", shader_name);
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.shared_size = total_lds;
   b.shader->info.num_ssbos = 6;

   const auto ro_acc = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_def *srcBuf = meta_slot_handle(b, 0u);
   nir_def *wtBuf = meta_slot_handle(b, 1u);
   nir_def *srcVA = (key.conv_path != 2u) ? nir_load_vulkan_descriptor(&b, 1, 64, srcBuf) : nullptr;
   nir_def *wtVA = (key.conv_path != 2u) ? nir_load_vulkan_descriptor(&b, 1, 64, wtBuf) : nullptr;
   nir_def *outBuf = meta_slot_handle(b, 2u);
   nir_def *biasBuf = (key.epilogue >= 1u) ? meta_slot_handle(b, 3u) : nullptr;
   nir_def *resBuf = (key.epilogue == 4u || key.epilogue == 5u) ? meta_slot_handle(b, 4u) : nullptr;
   nir_def *pc = meta_slot_handle(b, 5u);

   auto load_pc = [&](uint32_t off) -> nir_def * {
      return nir_read_first_invocation(&b, meta_load_ssbo_u32(b, pc, off));
   };
   nir_def *ic = load_pc(0u);
   nir_def *oc = load_pc(4u);
   nir_def *src_stride_x = load_pc(8u);
   nir_def *wt_stride_ic = load_pc(12u);
   nir_def *in_w = (key.conv_path != 0u) ? load_pc(16u) : nullptr;
   nir_def *in_h = (key.conv_path != 0u) ? load_pc(20u) : nullptr;
   nir_def *out_w = load_pc(24u);
   nir_def *kw = (key.conv_path != 0u) ? load_pc(32u) : nullptr;
   nir_def *kh = (key.conv_path == 1u) ? load_pc(36u) : nullptr;
   nir_def *wt_stride_k = (key.conv_path != 0u) ? load_pc(40u) : nullptr;
   nir_def *stride_x = (key.conv_path != 0u) ? load_pc(44u) : nullptr;
   nir_def *stride_y = (key.conv_path != 0u) ? load_pc(48u) : nullptr;
   nir_def *pad_off_x = (key.conv_path != 0u) ? load_pc(52u) : nullptr;
   nir_def *pad_off_y = (key.conv_path != 0u) ? load_pc(56u) : nullptr;
   nir_def *src_base_el = load_pc(64u);
   nir_def *wt_base_el = load_pc(68u);
   nir_def *k_total = (key.conv_path == 2u) ? load_pc(112u) : nullptr;
   nir_def *m_total = load_pc(116u);

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *sg = nir_ushr_imm(&b, tid, 5u);       /* 0..3 */
   nir_def *lane = nir_iand_imm(&b, tid, 31u);    /* 0..31 */
   nir_def *sg_m = nir_ishl_imm(&b, nir_ushr_imm(&b, sg, 1u), 5u); /* (sg >> 1) * 32 */
   nir_def *sg_n = nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1u), 5u); /* (sg & 1) * 32 */

   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *wg_m = nir_ishl_imm(&b, nir_channel(&b, wg, 0), 6u); /* wg.x * 64 */
   nir_def *wg_n = nir_ishl_imm(&b, nir_channel(&b, wg, 1), 6u); /* wg.y * 64 */

   struct glsl_cmat_description da_desc{};
   da_desc.rows = 16; da_desc.cols = 16; da_desc.element_type = static_cast<uint16_t>(GLSL_TYPE_BFLOAT16);
   da_desc.scope = SCOPE_SUBGROUP; da_desc.use = GLSL_CMAT_USE_A;
   struct glsl_cmat_description db_desc{};
   db_desc.rows = 16; db_desc.cols = 16; db_desc.element_type = static_cast<uint16_t>(GLSL_TYPE_BFLOAT16);
   db_desc.scope = SCOPE_SUBGROUP; db_desc.use = GLSL_CMAT_USE_B;
   struct glsl_cmat_description dc_desc{};
   dc_desc.rows = 16; dc_desc.cols = 16; dc_desc.element_type = static_cast<uint16_t>(GLSL_TYPE_FLOAT);
   dc_desc.scope = SCOPE_SUBGROUP; dc_desc.use = GLSL_CMAT_USE_ACCUMULATOR;

   nir_variable *acc[2][2];
   for (int rm = 0; rm < 2; ++rm) {
      for (int rn = 0; rn < 2; ++rn) {
         acc[rm][rn] = nir_local_variable_create(b.impl, glsl_cmat_type(&dc_desc), "conv_acc");
         nir_deref_instr *ad = nir_build_deref_var(&b, acc[rm][rn]);
         nir_cmat_construct(&b, &ad->def, nir_imm_float(&b, 0.0f));
      }
   }
   nir_variable *a_frag[2] = {
       nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "af0"),
       nir_local_variable_create(b.impl, glsl_cmat_type(&da_desc), "af1"),
   };
   nir_variable *b_frag[2] = {
       nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "bf0"),
       nir_local_variable_create(b.impl, glsl_cmat_type(&db_desc), "bf1"),
   };

   /* Branchless zero-mean RNA hi + exact FP32 residual + truncated lo bf16x2 packing.
    * Eliminates all 32x v_bfe_u32 + 32x v_add3_u32 per K-tile while keeping E[s] == 0
    * (no ReLU sign bias; dropped lo_a*lo_b <= 2^-16 per term) and preserving +-0.0. */
   auto split_f32x2_to_bf16 = [&](nir_def *a0, nir_def *a1, nir_def **out_lo_u32) -> nir_def * {
      nir_def *r0 = nir_iadd_imm(&b, a0, 0x8000);
      nir_def *r1 = nir_iadd_imm(&b, a1, 0x8000);
      nir_def *hi_u32 = nir_pack_32_2x16_split(&b, nir_u2u16(&b, nir_ushr_imm(&b, r0, 16u)),
                                               nir_u2u16(&b, nir_ushr_imm(&b, r1, 16u)));
      if (out_lo_u32) {
         nir_def *s0 = nir_fsub(&b, a0, nir_iand_imm(&b, r0, static_cast<int>(0xFFFF0000u)));
         nir_def *s1 = nir_fsub(&b, a1, nir_iand_imm(&b, r1, static_cast<int>(0xFFFF0000u)));
         *out_lo_u32 = nir_pack_32_2x16_split(&b, nir_u2u16(&b, nir_ushr_imm(&b, s0, 16u)),
                                              nir_u2u16(&b, nir_ushr_imm(&b, s1, 16u)));
      }
      return hi_u32;
   };
   auto store_a_vec4_lds = [&](nir_def *byte_off, nir_def *v4, nir_def *valid_mask = nullptr) {
      nir_def *lp0 = nullptr, *lp1 = nullptr;
      nir_def *hp0 = split_f32x2_to_bf16(nir_channel(&b, v4, 0), nir_channel(&b, v4, 1),
                                         key.split_bf16 ? &lp0 : nullptr);
      nir_def *hp1 = split_f32x2_to_bf16(nir_channel(&b, v4, 2), nir_channel(&b, v4, 3),
                                         key.split_bf16 ? &lp1 : nullptr);
      if (valid_mask) {
         nir_def *z0 = nir_imm_int(&b, 0);
         hp0 = nir_bcsel(&b, valid_mask, hp0, z0);
         hp1 = nir_bcsel(&b, valid_mask, hp1, z0);
         if (key.split_bf16) {
            lp0 = nir_bcsel(&b, valid_mask, lp0, z0);
            lp1 = nir_bcsel(&b, valid_mask, lp1, z0);
         }
      }
      nir_store_shared(&b, nir_vec2(&b, hp0, hp1), byte_off, .write_mask = 0x3, .align_mul = 8);
      if (key.split_bf16) {
         nir_store_shared(&b, nir_vec2(&b, lp0, lp1), nir_iadd_imm(&b, byte_off, static_cast<int>(kShALoOff)),
                          .write_mask = 0x3, .align_mul = 8);
      }
   };
   /* Transpose B on the fly into col-major shB[64 N][kLdsBStride K]:
    * w0 holds (k_even, bn_c + 0..3), w1 holds (k_even + 1, bn_c + 0..3).
    * Pack (w0[j], w1[j]) into bf16x2 u32 per N col -> 2x ds_write2_b32, zero shuffles! */
   auto store_b_pair_lds = [&](nir_def *b_base_byte, nir_def *w0, nir_def *w1, nir_def *valid_mask = nullptr) {
      const uint32_t col_stride_bytes = kLdsBStride * 2u;
      nir_def *z0 = valid_mask ? nir_imm_int(&b, 0) : nullptr;
      for (uint32_t j = 0u; j < 4u; ++j) {
         nir_def *lo_j = nullptr;
         nir_def *hi_j = split_f32x2_to_bf16(nir_channel(&b, w0, j), nir_channel(&b, w1, j),
                                             key.split_bf16 ? &lo_j : nullptr);
         if (valid_mask) {
            hi_j = nir_bcsel(&b, valid_mask, hi_j, z0);
            if (key.split_bf16)
               lo_j = nir_bcsel(&b, valid_mask, lo_j, z0);
         }
         nir_store_shared(&b, hi_j,
                          nir_iadd_imm(&b, b_base_byte, static_cast<int>(kShBHiOff + j * col_stride_bytes)),
                          .write_mask = 1, .align_mul = 4);
         if (key.split_bf16) {
            nir_store_shared(&b, lo_j,
                             nir_iadd_imm(&b, b_base_byte, static_cast<int>(kShBLoOff + j * col_stride_bytes)),
                             .write_mask = 1, .align_mul = 4);
         }
      }
   };

   auto load_f32_or_zero = [&](nir_def *cond, nir_def *buf, nir_def *el_idx) -> nir_def * {
      nir_if *lif = nir_push_if(&b, cond);
      nir_def *lv = nir_load_ssbo(&b, 1, 32, buf, nir_ishl_imm(&b, el_idx, 2u),
                                  .access = ro_acc, .align_mul = 4);
      nir_push_else(&b, lif);
      nir_def *zv = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, lif);
      return nir_if_phi(&b, lv, zv);
   };

   auto load_f32x4_clamped = [&](nir_def *row_ok, nir_def *col_base, nir_def *col_lim,
                                 nir_def *buf, nir_def *el_base) -> nir_def * {
      nir_def *full_ok = nir_iand(&b, row_ok, nir_ult(&b, nir_iadd_imm(&b, col_base, 3), col_lim));
      nir_if *fif = nir_push_if(&b, full_ok);
      nir_def *v_fast = nir_load_ssbo(&b, 4, 32, buf, nir_ishl_imm(&b, el_base, 2u),
                                      .access = ro_acc, .align_mul = 4);
      nir_push_else(&b, fif);
      nir_if *pif = nir_push_if(&b, nir_iand(&b, row_ok, nir_ult(&b, col_base, col_lim)));
      nir_def *c0 = nir_load_ssbo(&b, 1, 32, buf, nir_ishl_imm(&b, el_base, 2u),
                                  .access = ro_acc, .align_mul = 4);
      nir_def *c1 = load_f32_or_zero(nir_ult(&b, nir_iadd_imm(&b, col_base, 1), col_lim), buf,
                                     nir_iadd_imm(&b, el_base, 1));
      nir_def *c2 = load_f32_or_zero(nir_ult(&b, nir_iadd_imm(&b, col_base, 2), col_lim), buf,
                                     nir_iadd_imm(&b, el_base, 2));
      nir_def *c3 = nir_imm_float(&b, 0.0f);
      nir_def *v_part = nir_vec4(&b, c0, c1, c2, c3);
      nir_push_else(&b, pif);
      nir_def *v_zero = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      nir_pop_if(&b, pif);
      nir_def *v_slow = nir_if_phi(&b, v_part, v_zero);
      nir_pop_if(&b, fif);
      return nir_if_phi(&b, v_fast, v_slow);
   };

   auto emit_mma_compute = [&]() {
      /* Derive wave LDS bases locally from tid to avoid pinning VGPRs across the K-loop. */
      nir_def *sg_l = nir_ushr_imm(&b, tid, 5u);
      nir_def *sg_a_off0 = nir_imul_imm(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, sg_l, 1u), 5u),
                                        static_cast<int>(kLdsAStride * 2u));
      nir_def *sg_b_off0 = nir_imul_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, sg_l, 1u), 5u),
                                        static_cast<int>(kLdsBStride * 2u));

      auto cmat_load_shared = [&](nir_variable *dst_var, nir_def *byte_off, uint32_t stride_el,
                                  enum glsl_matrix_layout layout) {
         nir_deref_instr *dst = nir_build_deref_var(&b, dst_var);
         nir_deref_instr *src = nir_build_deref_cast(&b, byte_off, nir_var_mem_shared,
                                                     glsl_scalar_type(GLSL_TYPE_BFLOAT16), 16u);
         nir_cmat_load(&b, &dst->def, &src->def, nir_imm_int(&b, static_cast<int>(stride_el)),
                       .matrix_layout = layout);
      };
      auto cmat_mma_1x1 = [&](nir_variable *av, nir_variable *bv, int rm, int rn) {
         nir_deref_instr *da = nir_build_deref_var(&b, av);
         nir_deref_instr *db = nir_build_deref_var(&b, bv);
         nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
         nir_cmat_muladd(&b, &dc->def, &da->def, &db->def, &dc->def,
                         .saturate = false,
                         .cmat_signed_mask = static_cast<nir_cmat_signed>(0));
      };
      nir_def *sg_a_off1 = nir_iadd_imm(&b, sg_a_off0, static_cast<int>(16u * kLdsAStride * 2u));
      nir_def *sg_b_off1 = nir_iadd_imm(&b, sg_b_off0, static_cast<int>(16u * kLdsBStride * 2u));

      cmat_load_shared(b_frag[0], nir_iadd_imm(&b, sg_b_off0, static_cast<int>(kShBHiOff)),
                       kLdsBStride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
      cmat_load_shared(b_frag[1], nir_iadd_imm(&b, sg_b_off1, static_cast<int>(kShBHiOff)),
                       kLdsBStride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);

      if (!key.split_bf16) {
         /* 1-pass BF16: 8x conflict-free ds_read_b64 + 4x v_wmma, peak 12 frag VGPRs. */
         cmat_load_shared(a_frag[0], sg_a_off0, kLdsAStride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         cmat_mma_1x1(a_frag[0], b_frag[0], 0, 0);
         cmat_mma_1x1(a_frag[0], b_frag[1], 0, 1);
         cmat_load_shared(a_frag[0], sg_a_off1, kLdsAStride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         cmat_mma_1x1(a_frag[0], b_frag[0], 1, 0);
         cmat_mma_1x1(a_frag[0], b_frag[1], 1, 1);
      } else {
         /* 3-term split BF16: ZERO redundant LDS loads (16x conflict-free ds_read_b64 vs 20x)
          * with peak 16 frag VGPRs: a_lo*b_hi -> a_hi*b_hi (keeps a_hi[0..1] live) -> a_hi*b_lo. */
         cmat_load_shared(a_frag[0], nir_iadd_imm(&b, sg_a_off0, static_cast<int>(kShALoOff)),
                          kLdsAStride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         cmat_mma_1x1(a_frag[0], b_frag[0], 0, 0);
         cmat_mma_1x1(a_frag[0], b_frag[1], 0, 1);
         cmat_load_shared(a_frag[0], nir_iadd_imm(&b, sg_a_off1, static_cast<int>(kShALoOff)),
                          kLdsAStride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         cmat_mma_1x1(a_frag[0], b_frag[0], 1, 0);
         cmat_mma_1x1(a_frag[0], b_frag[1], 1, 1);

         cmat_load_shared(a_frag[0], sg_a_off0, kLdsAStride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         cmat_mma_1x1(a_frag[0], b_frag[0], 0, 0);
         cmat_mma_1x1(a_frag[0], b_frag[1], 0, 1);
         cmat_load_shared(a_frag[1], sg_a_off1, kLdsAStride, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         cmat_mma_1x1(a_frag[1], b_frag[0], 1, 0);
         cmat_mma_1x1(a_frag[1], b_frag[1], 1, 1);

         cmat_load_shared(b_frag[0], nir_iadd_imm(&b, sg_b_off0, static_cast<int>(kShBLoOff)),
                          kLdsBStride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         cmat_mma_1x1(a_frag[0], b_frag[0], 0, 0);
         cmat_mma_1x1(a_frag[1], b_frag[0], 1, 0);
         cmat_load_shared(b_frag[0], nir_iadd_imm(&b, sg_b_off1, static_cast<int>(kShBLoOff)),
                          kLdsBStride, GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
         cmat_mma_1x1(a_frag[0], b_frag[0], 0, 1);
         cmat_mma_1x1(a_frag[1], b_frag[0], 1, 1);
      }
   };
   auto emit_mma_tile = [&]() {
      meta_emit_wg_shared_barrier(b);
      emit_mma_compute();
      meta_emit_wg_shared_barrier(b);
   };

   /* Cooperative load coordinates for A (64x16) and B (16x64 -> col-major [64 N][kLdsBStride K]).
    * Each thread owns 2 adjacent K rows (2*(tid>>4) and +1) x 4 consecutive N cols of B. */
   nir_def *am_r0 = nir_ushr_imm(&b, tid, 2u);                      /* 0..31 */
   nir_def *am_r1 = nir_iadd_imm(&b, am_r0, 32);                    /* 32..63 */
   nir_def *ak_c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 3u), 2u); /* 0, 4, 8, 12 */

   nir_def *bk_r0 = nir_ishl_imm(&b, nir_ushr_imm(&b, tid, 4u), 1u); /* 0, 2, ..., 14 */
   nir_def *bk_r1 = nir_ior_imm(&b, bk_r0, 1);                       /* 1, 3, ..., 15 */
   nir_def *bn_c = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 15u), 2u); /* 0, 4, ..., 60 */

   /* Derive row-1 A LDS offset via constant imm (+1280) and single col-major B base offset. */
   nir_def *a_dst0_byte = nir_ishl_imm(&b, nir_iadd(&b, nir_imul_imm(&b, am_r0, static_cast<int>(kLdsAStride)), ak_c), 1u);
   nir_def *a_dst1_byte = nir_iadd_imm(&b, a_dst0_byte, static_cast<int>(32u * kLdsAStride * 2u));
   nir_def *b_dst_byte = nir_ishl_imm(&b, nir_iadd(&b, nir_imul_imm(&b, bn_c, static_cast<int>(kLdsBStride)), bk_r0), 1u);

   nir_def *m0 = nir_iadd(&b, wg_m, am_r0);
   nir_def *m1 = nir_iadd(&b, wg_m, am_r1);
   nir_def *m0_ok = nir_ult(&b, m0, m_total);
   nir_def *m1_ok = nir_ult(&b, m1, m_total);
   nir_def *wg_n_bn = nir_iadd(&b, wg_n, bn_c);
   nir_def *n4_ok = nir_ult(&b, nir_iadd_imm(&b, wg_n_bn, 3), oc);
   nir_def *bn_c_safe = nir_bcsel(&b, n4_ok, bn_c, nir_imm_int(&b, 0));
   nir_def *oc_vec4_fast = nir_iand(&b, nir_ieq_imm(&b, nir_iand_imm(&b, oc, 3), 0),
                                    nir_ult(&b, nir_iadd_imm(&b, wg_n, 3), oc));

   if (key.conv_path == 0u) {
      /* Fast path 0: 1x1 convolution (pure NHWC GEMM) with software-pipelined global_load_b128
       * overlapped against 12x/4x v_wmma and branchless safe-address clamping for partial M/N tiles. */
      nir_def *src_row0 = nir_iadd(&b, src_base_el, nir_imul(&b, m0, src_stride_x));
      nir_def *src_row1 = nir_iadd(&b, src_base_el, nir_imul(&b, m1, src_stride_x));
      nir_def *wt_step_el = nir_ishl_imm(&b, wt_stride_ic, 4u);
      nir_def *wt_stride_ic_bytes64 = nir_ishl_imm(&b, nir_u2u64(&b, wt_stride_ic), 2u);
      nir_def *wt_step_bytes64 = nir_ishl_imm(&b, nir_u2u64(&b, wt_stride_ic), 6u);
      nir_def *k_main = nir_iand_imm(&b, ic, static_cast<int>(~15u));
      nir_def *p0_fast_ok = nir_iand(&b, oc_vec4_fast, nir_ine_imm(&b, m_total, 0));

      nir_if *p0_fast_if = nir_push_if(&b, p0_fast_ok);
      {
         nir_def *src_off0 = nir_u2u64(&b, nir_ishl_imm(&b, nir_iadd(&b, nir_bcsel(&b, m0_ok, src_row0, src_base_el), ak_c), 2u));
         nir_def *src_off1 = nir_u2u64(&b, nir_ishl_imm(&b, nir_iadd(&b, nir_bcsel(&b, m1_ok, src_row1, src_base_el), ak_c), 2u));
         nir_def *wt_off = nir_u2u64(&b, nir_ishl_imm(&b, nir_iadd(&b, nir_iadd(&b, wt_base_el, nir_imul(&b, bk_r0, wt_stride_ic)),
                                                                   nir_iadd(&b, wg_n, bn_c_safe)), 2u));

         nir_if *has_main = nir_push_if(&b, nir_ine_imm(&b, k_main, 0));
         {
            /* Prologue: load tile 0 (k0 = 0), convert & store to LDS, barrier. */
            nir_def *p_v0 = nir_load_global(&b, 4, 32, nir_iadd(&b, srcVA, src_off0), .access = ro_acc, .align_mul = 4);
            nir_def *p_v1 = nir_load_global(&b, 4, 32, nir_iadd(&b, srcVA, src_off1), .access = ro_acc, .align_mul = 4);
            nir_def *p_w0 = nir_load_global(&b, 4, 32, nir_iadd(&b, wtVA, wt_off), .access = ro_acc, .align_mul = 4);
            nir_def *p_w1 = nir_load_global(&b, 4, 32, nir_iadd(&b, nir_iadd(&b, wtVA, wt_stride_ic_bytes64), wt_off),
                                            .access = ro_acc, .align_mul = 4);
            store_a_vec4_lds(a_dst0_byte, p_v0, m0_ok);
            store_a_vec4_lds(a_dst1_byte, p_v1, m1_ok);
            store_b_pair_lds(b_dst_byte, p_w0, p_w1, n4_ok);
            meta_emit_wg_shared_barrier(b);

            /* Peeled software-pipelined K-loop: prefetch tile k_next while computing tile k_next-16. */
            nir_if *has_multi = nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, 16), k_main));
            {
               nir_variable *kn_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k_next");
               nir_variable *sva_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "src_va");
               nir_variable *wva_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "wt_va");
               nir_store_var(&b, kn_var, nir_imm_int(&b, 16), 1);
               nir_store_var(&b, sva_var, nir_iadd_imm(&b, srcVA, 64), 1);
               nir_store_var(&b, wva_var, nir_iadd(&b, wtVA, wt_step_bytes64), 1);

               nir_loop *k_loop = nir_push_loop(&b);
               nir_def *kn = nir_load_var(&b, kn_var);
               nir_def *sva = nir_load_var(&b, sva_var);
               nir_def *wva0 = nir_load_var(&b, wva_var);
               nir_def *wva1 = nir_iadd(&b, wva0, wt_stride_ic_bytes64);

               /* 1. Issue all 4 async global_load_b128 for next tile (pure SGPR base + invariant VGPR off). */
               nir_def *nv0 = nir_load_global(&b, 4, 32, nir_iadd(&b, sva, src_off0), .access = ro_acc, .align_mul = 4);
               nir_def *nv1 = nir_load_global(&b, 4, 32, nir_iadd(&b, sva, src_off1), .access = ro_acc, .align_mul = 4);
               nir_def *nw0 = nir_load_global(&b, 4, 32, nir_iadd(&b, wva0, wt_off), .access = ro_acc, .align_mul = 4);
               nir_def *nw1 = nir_load_global(&b, 4, 32, nir_iadd(&b, wva1, wt_off), .access = ro_acc, .align_mul = 4);

               /* 2. Compute current tile from LDS (16x/8x conflict-free ds_read_b64 + 12x/4x v_wmma). */
               emit_mma_compute();
               meta_emit_wg_shared_barrier(b);

               /* 3. Convert prefetched next tile & store to LDS + barrier. */
               store_a_vec4_lds(a_dst0_byte, nv0, m0_ok);
               store_a_vec4_lds(a_dst1_byte, nv1, m1_ok);
               store_b_pair_lds(b_dst_byte, nw0, nw1, n4_ok);
               meta_emit_wg_shared_barrier(b);

               nir_def *kn_next = nir_iadd_imm(&b, kn, 16);
               nir_store_var(&b, kn_var, kn_next, 1);
               nir_store_var(&b, sva_var, nir_iadd_imm(&b, sva, 64), 1);
               nir_store_var(&b, wva_var, nir_iadd(&b, wva0, wt_step_bytes64), 1);
               nir_if *k_done = nir_push_if(&b, nir_uge(&b, kn_next, k_main));
               nir_jump(&b, nir_jump_break);
               nir_pop_if(&b, k_done);
               nir_pop_loop(&b, k_loop);
            }
            nir_pop_if(&b, has_multi);

            /* Epilogue: compute last full tile & drain LDS before optional tail / shOut reuse. */
            emit_mma_compute();
            meta_emit_wg_shared_barrier(b);
         }
         nir_pop_if(&b, has_main);

         /* Optional partial K%16 tail (zero overhead when ic % 16 == 0). */
         nir_if *has_tail = nir_push_if(&b, nir_ult(&b, k_main, ic));
         {
            nir_def *k_a = nir_iadd(&b, k_main, ak_c);
            nir_def *k_b0 = nir_iadd(&b, k_main, bk_r0);
            nir_def *k_b1 = nir_iadd(&b, k_main, bk_r1);
            nir_def *wt_row0 = nir_iadd(&b, nir_iadd(&b, wt_base_el, nir_imul(&b, k_b0, wt_stride_ic)), wg_n_bn);
            nir_def *wt_row1 = nir_iadd(&b, wt_row0, wt_stride_ic);
            store_a_vec4_lds(a_dst0_byte, load_f32x4_clamped(m0_ok, k_a, ic, srcBuf, nir_iadd(&b, src_row0, k_a)));
            store_a_vec4_lds(a_dst1_byte, load_f32x4_clamped(m1_ok, k_a, ic, srcBuf, nir_iadd(&b, src_row1, k_a)));
            nir_def *w0 = load_f32x4_clamped(nir_ult(&b, k_b0, ic), wg_n_bn, oc, wtBuf, wt_row0);
            nir_def *w1 = load_f32x4_clamped(nir_ult(&b, k_b1, ic), wg_n_bn, oc, wtBuf, wt_row1);
            store_b_pair_lds(b_dst_byte, w0, w1);
            emit_mma_tile();
         }
         nir_pop_if(&b, has_tail);
      }
      nir_push_else(&b, p0_fast_if);
      {
         /* Fallback for non-multiple-of-4 OC: exact clamped K-loop. */
         nir_def *wt_row0_init = nir_iadd(&b, nir_iadd(&b, wt_base_el, nir_imul(&b, bk_r0, wt_stride_ic)), wg_n_bn);
         nir_variable *k0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k0");
         nir_variable *wt_row0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "wt_r0");
         nir_store_var(&b, k0_var, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, wt_row0_var, wt_row0_init, 1);
         nir_loop *k_loop = nir_push_loop(&b);
         nir_def *k0 = nir_load_var(&b, k0_var);
         nir_if *k_done = nir_push_if(&b, nir_uge(&b, k0, ic));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, k_done);

         nir_def *k_a = nir_iadd(&b, k0, ak_c);
         nir_def *k_b0 = nir_iadd(&b, k0, bk_r0);
         nir_def *k_b1 = nir_iadd(&b, k0, bk_r1);
         nir_def *wt_row0 = nir_load_var(&b, wt_row0_var);
         nir_def *wt_row1 = nir_iadd(&b, wt_row0, wt_stride_ic);
         store_a_vec4_lds(a_dst0_byte, load_f32x4_clamped(m0_ok, k_a, ic, srcBuf, nir_iadd(&b, src_row0, k_a)));
         store_a_vec4_lds(a_dst1_byte, load_f32x4_clamped(m1_ok, k_a, ic, srcBuf, nir_iadd(&b, src_row1, k_a)));
         nir_def *w0 = load_f32x4_clamped(nir_ult(&b, k_b0, ic), wg_n_bn, oc, wtBuf, wt_row0);
         nir_def *w1 = load_f32x4_clamped(nir_ult(&b, k_b1, ic), wg_n_bn, oc, wtBuf, wt_row1);
         store_b_pair_lds(b_dst_byte, w0, w1);

         emit_mma_tile();
         nir_store_var(&b, k0_var, nir_iadd_imm(&b, k0, 16), 1);
         nir_store_var(&b, wt_row0_var, nir_iadd(&b, wt_row0, wt_step_el), 1);
         nir_pop_loop(&b, k_loop);
      }
      nir_pop_if(&b, p0_fast_if);
   } else if (key.conv_path == 1u) {
      /* Fast path 1: KxK convolution with IC % 16 == 0 (software-pipelined c0 loop, branchless
       * safe-address clamping for border pixels & partial OC%4==0 tiles, zero div/mod in c0). */
      nir_def *oy0 = nir_udiv(&b, m0, out_w);
      nir_def *ox0 = nir_isub(&b, m0, nir_imul(&b, oy0, out_w));
      nir_def *in_x0_base = nir_iadd(&b, nir_imul(&b, ox0, stride_x), pad_off_x);
      nir_def *in_y0_base = nir_iadd(&b, nir_imul(&b, oy0, stride_y), pad_off_y);

      nir_def *oy1 = nir_udiv(&b, m1, out_w);
      nir_def *ox1 = nir_isub(&b, m1, nir_imul(&b, oy1, out_w));
      nir_def *in_x1_base = nir_iadd(&b, nir_imul(&b, ox1, stride_x), pad_off_x);
      nir_def *in_y1_base = nir_iadd(&b, nir_imul(&b, oy1, stride_y), pad_off_y);
      nir_def *wt_b0_off = nir_iadd(&b, nir_imul(&b, bk_r0, wt_stride_ic), wg_n_bn);
      nir_def *wt_off_safe = nir_u2u64(&b, nir_ishl_imm(&b, nir_iadd(&b, nir_imul(&b, bk_r0, wt_stride_ic),
                                                                     nir_iadd(&b, wg_n, bn_c_safe)), 2u));
      nir_def *wt_step_el = nir_ishl_imm(&b, wt_stride_ic, 4u);
      nir_def *wt_stride_ic_bytes64 = nir_ishl_imm(&b, nir_u2u64(&b, wt_stride_ic), 2u);
      nir_def *wt_step_bytes64 = nir_ishl_imm(&b, nir_u2u64(&b, wt_stride_ic), 6u);
      nir_def *zero_i = nir_imm_int(&b, 0);
      nir_def *p1_fast_ok = nir_iand(&b, oc_vec4_fast,
                                     nir_iand(&b, nir_ine_imm(&b, in_w, 0), nir_ine_imm(&b, in_h, 0)));

      nir_variable *ky_var = nir_local_variable_create(b.impl, glsl_uint_type(), "ky");
      nir_store_var(&b, ky_var, zero_i, 1);
      nir_loop *ky_loop = nir_push_loop(&b);
      nir_def *ky = nir_load_var(&b, ky_var);
      nir_if *ky_done = nir_push_if(&b, nir_uge(&b, ky, kh));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, ky_done);

      nir_def *iy0 = nir_iadd(&b, in_y0_base, ky);
      nir_def *iy1 = nir_iadd(&b, in_y1_base, ky);
      nir_def *y0_ok = nir_iand(&b, m0_ok, nir_iand(&b, nir_ige(&b, iy0, zero_i), nir_ilt(&b, iy0, in_h)));
      nir_def *y1_ok = nir_iand(&b, m1_ok, nir_iand(&b, nir_ige(&b, iy1, zero_i), nir_ilt(&b, iy1, in_h)));

      nir_variable *kx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "kx");
      nir_store_var(&b, kx_var, zero_i, 1);
      nir_loop *kx_loop = nir_push_loop(&b);
      nir_def *kx = nir_load_var(&b, kx_var);
      nir_if *kx_done = nir_push_if(&b, nir_uge(&b, kx, kw));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, kx_done);

      nir_def *ix0 = nir_iadd(&b, in_x0_base, kx);
      nir_def *ix1 = nir_iadd(&b, in_x1_base, kx);
      nir_def *p0_ok = nir_iand(&b, y0_ok, nir_iand(&b, nir_ige(&b, ix0, zero_i), nir_ilt(&b, ix0, in_w)));
      nir_def *p1_ok = nir_iand(&b, y1_ok, nir_iand(&b, nir_ige(&b, ix1, zero_i), nir_ilt(&b, ix1, in_w)));
      nir_def *pix0 = nir_iadd(&b, src_base_el,
                               nir_imul(&b, nir_iadd(&b, nir_imul(&b, iy0, in_w), ix0), src_stride_x));
      nir_def *pix1 = nir_iadd(&b, src_base_el,
                               nir_imul(&b, nir_iadd(&b, nir_imul(&b, iy1, in_w), ix1), src_stride_x));
      nir_def *wt_tap = nir_iadd(&b, wt_base_el,
                                 nir_imul(&b, nir_iadd(&b, nir_imul(&b, ky, kw), kx), wt_stride_k));

      nir_if *p1_fast_if = nir_push_if(&b, nir_iand(&b, p1_fast_ok, nir_ine_imm(&b, ic, 0)));
      {
         nir_def *src_off0 = nir_u2u64(&b, nir_ishl_imm(&b, nir_iadd(&b, nir_bcsel(&b, p0_ok, pix0, src_base_el), ak_c), 2u));
         nir_def *src_off1 = nir_u2u64(&b, nir_ishl_imm(&b, nir_iadd(&b, nir_bcsel(&b, p1_ok, pix1, src_base_el), ak_c), 2u));
         nir_def *wt_va_tap = nir_iadd(&b, wtVA, nir_ishl_imm(&b, nir_u2u64(&b, wt_tap), 2u));

         /* Prologue: load c0 = 0, convert & store to LDS, barrier. */
         nir_def *p_v0 = nir_load_global(&b, 4, 32, nir_iadd(&b, srcVA, src_off0), .access = ro_acc, .align_mul = 4);
         nir_def *p_v1 = nir_load_global(&b, 4, 32, nir_iadd(&b, srcVA, src_off1), .access = ro_acc, .align_mul = 4);
         nir_def *p_w0 = nir_load_global(&b, 4, 32, nir_iadd(&b, wt_va_tap, wt_off_safe), .access = ro_acc, .align_mul = 4);
         nir_def *p_w1 = nir_load_global(&b, 4, 32, nir_iadd(&b, nir_iadd(&b, wt_va_tap, wt_stride_ic_bytes64), wt_off_safe),
                                         .access = ro_acc, .align_mul = 4);
         store_a_vec4_lds(a_dst0_byte, p_v0, p0_ok);
         store_a_vec4_lds(a_dst1_byte, p_v1, p1_ok);
         store_b_pair_lds(b_dst_byte, p_w0, p_w1, n4_ok);
         meta_emit_wg_shared_barrier(b);

         /* Peeled software-pipelined c0 loop: overlap next c0 tile's 4x global_load_b128 with 12x/4x v_wmma. */
         nir_if *has_multi = nir_push_if(&b, nir_ult(&b, nir_imm_int(&b, 16), ic));
         {
            nir_variable *cn_var = nir_local_variable_create(b.impl, glsl_uint_type(), "c_next");
            nir_variable *sva_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "src_va");
            nir_variable *wva_var = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "wt_va");
            nir_store_var(&b, cn_var, nir_imm_int(&b, 16), 1);
            nir_store_var(&b, sva_var, nir_iadd_imm(&b, srcVA, 64), 1);
            nir_store_var(&b, wva_var, nir_iadd(&b, wt_va_tap, wt_step_bytes64), 1);

            nir_loop *c_loop = nir_push_loop(&b);
            nir_def *cn = nir_load_var(&b, cn_var);
            nir_def *sva = nir_load_var(&b, sva_var);
            nir_def *wva0 = nir_load_var(&b, wva_var);
            nir_def *wva1 = nir_iadd(&b, wva0, wt_stride_ic_bytes64);

            nir_def *nv0 = nir_load_global(&b, 4, 32, nir_iadd(&b, sva, src_off0), .access = ro_acc, .align_mul = 4);
            nir_def *nv1 = nir_load_global(&b, 4, 32, nir_iadd(&b, sva, src_off1), .access = ro_acc, .align_mul = 4);
            nir_def *nw0 = nir_load_global(&b, 4, 32, nir_iadd(&b, wva0, wt_off_safe), .access = ro_acc, .align_mul = 4);
            nir_def *nw1 = nir_load_global(&b, 4, 32, nir_iadd(&b, wva1, wt_off_safe), .access = ro_acc, .align_mul = 4);

            emit_mma_compute();
            meta_emit_wg_shared_barrier(b);

            store_a_vec4_lds(a_dst0_byte, nv0, p0_ok);
            store_a_vec4_lds(a_dst1_byte, nv1, p1_ok);
            store_b_pair_lds(b_dst_byte, nw0, nw1, n4_ok);
            meta_emit_wg_shared_barrier(b);

            nir_def *cn_next = nir_iadd_imm(&b, cn, 16);
            nir_store_var(&b, cn_var, cn_next, 1);
            nir_store_var(&b, sva_var, nir_iadd_imm(&b, sva, 64), 1);
            nir_store_var(&b, wva_var, nir_iadd(&b, wva0, wt_step_bytes64), 1);
            nir_if *c_done = nir_push_if(&b, nir_uge(&b, cn_next, ic));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, c_done);
            nir_pop_loop(&b, c_loop);
         }
         nir_pop_if(&b, has_multi);

         /* Epilogue: compute final c0 tile & drain LDS before next tap / shOut reuse. */
         emit_mma_compute();
         meta_emit_wg_shared_barrier(b);
      }
      nir_push_else(&b, p1_fast_if);
      {
         /* Fallback for non-multiple-of-4 OC: exact clamped c0 loop. */
         nir_variable *c0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "c0");
         nir_variable *wt_row0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "wt_r0");
         nir_store_var(&b, c0_var, zero_i, 1);
         nir_store_var(&b, wt_row0_var, nir_iadd(&b, wt_tap, wt_b0_off), 1);
         nir_loop *c_loop = nir_push_loop(&b);
         nir_def *c0 = nir_load_var(&b, c0_var);
         nir_if *c_done = nir_push_if(&b, nir_uge(&b, c0, ic));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, c_done);

         nir_def *cc = nir_iadd(&b, c0, ak_c);
         nir_def *wt_row0 = nir_load_var(&b, wt_row0_var);
         nir_def *wt_row1 = nir_iadd(&b, wt_row0, wt_stride_ic);

         nir_if *p0_if = nir_push_if(&b, p0_ok);
         nir_def *lv0 = nir_load_ssbo(&b, 4, 32, srcBuf, nir_ishl_imm(&b, nir_iadd(&b, pix0, cc), 2u),
                                      .access = ro_acc, .align_mul = 4);
         nir_push_else(&b, p0_if);
         nir_def *zv0 = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
         nir_pop_if(&b, p0_if);
         store_a_vec4_lds(a_dst0_byte, nir_if_phi(&b, lv0, zv0));

         nir_if *p1_if = nir_push_if(&b, p1_ok);
         nir_def *lv1 = nir_load_ssbo(&b, 4, 32, srcBuf, nir_ishl_imm(&b, nir_iadd(&b, pix1, cc), 2u),
                                      .access = ro_acc, .align_mul = 4);
         nir_push_else(&b, p1_if);
         nir_def *zv1 = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
         nir_pop_if(&b, p1_if);
         store_a_vec4_lds(a_dst1_byte, nir_if_phi(&b, lv1, zv1));

         nir_def *t1 = nir_imm_true(&b);
         nir_def *w0 = load_f32x4_clamped(t1, wg_n_bn, oc, wtBuf, wt_row0);
         nir_def *w1 = load_f32x4_clamped(t1, wg_n_bn, oc, wtBuf, wt_row1);
         store_b_pair_lds(b_dst_byte, w0, w1);

         emit_mma_tile();
         nir_store_var(&b, c0_var, nir_iadd_imm(&b, c0, 16), 1);
         nir_store_var(&b, wt_row0_var, nir_iadd(&b, wt_row0, wt_step_el), 1);
         nir_pop_loop(&b, c_loop);
      }
      nir_pop_if(&b, p1_fast_if);

      nir_store_var(&b, kx_var, nir_iadd_imm(&b, kx, 1), 1);
      nir_pop_loop(&b, kx_loop);

      nir_store_var(&b, ky_var, nir_iadd_imm(&b, ky, 1), 1);
      nir_pop_loop(&b, ky_loop);
   } else {
      /* Path 2: General KxK convolution for arbitrary IC with flattened K. */
      nir_def *oy0 = nir_udiv(&b, m0, out_w);
      nir_def *ox0 = nir_isub(&b, m0, nir_imul(&b, oy0, out_w));
      nir_def *in_x0_base = nir_iadd(&b, nir_imul(&b, ox0, stride_x), pad_off_x);
      nir_def *in_y0_base = nir_iadd(&b, nir_imul(&b, oy0, stride_y), pad_off_y);

      nir_def *oy1 = nir_udiv(&b, m1, out_w);
      nir_def *ox1 = nir_isub(&b, m1, nir_imul(&b, oy1, out_w));
      nir_def *in_x1_base = nir_iadd(&b, nir_imul(&b, ox1, stride_x), pad_off_x);
      nir_def *in_y1_base = nir_iadd(&b, nir_imul(&b, oy1, stride_y), pad_off_y);
      nir_def *zero_i = nir_imm_int(&b, 0);

      nir_variable *k0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k0");
      nir_store_var(&b, k0_var, zero_i, 1);
      nir_loop *k_loop = nir_push_loop(&b);
      nir_def *k0 = nir_load_var(&b, k0_var);
      nir_if *k_done = nir_push_if(&b, nir_uge(&b, k0, k_total));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, k_done);

      nir_def *v0_ch[4], *v1_ch[4];
      for (uint32_t j = 0u; j < 4u; ++j) {
         nir_def *kk = nir_iadd_imm(&b, nir_iadd(&b, k0, ak_c), static_cast<int>(j));
         nir_if *kk_if = nir_push_if(&b, nir_ult(&b, kk, k_total));
         nir_def *tap = nir_udiv(&b, kk, ic);
         nir_def *cc = nir_isub(&b, kk, nir_imul(&b, tap, ic));
         nir_def *ky = nir_udiv(&b, tap, kw);
         nir_def *kx = nir_isub(&b, tap, nir_imul(&b, ky, kw));

         nir_def *iy0 = nir_iadd(&b, in_y0_base, ky);
         nir_def *ix0 = nir_iadd(&b, in_x0_base, kx);
         nir_def *ok0 = nir_iand(&b, m0_ok,
                                 nir_iand(&b, nir_iand(&b, nir_ige(&b, iy0, zero_i), nir_ilt(&b, iy0, in_h)),
                                          nir_iand(&b, nir_ige(&b, ix0, zero_i), nir_ilt(&b, ix0, in_w))));
         nir_def *sidx0 = nir_iadd(&b, nir_iadd(&b, src_base_el,
                                                nir_imul(&b, nir_iadd(&b, nir_imul(&b, iy0, in_w), ix0), src_stride_x)),
                                   cc);
         nir_def *lv0 = load_f32_or_zero(ok0, srcBuf, sidx0);

         nir_def *iy1 = nir_iadd(&b, in_y1_base, ky);
         nir_def *ix1 = nir_iadd(&b, in_x1_base, kx);
         nir_def *ok1 = nir_iand(&b, m1_ok,
                                 nir_iand(&b, nir_iand(&b, nir_ige(&b, iy1, zero_i), nir_ilt(&b, iy1, in_h)),
                                          nir_iand(&b, nir_ige(&b, ix1, zero_i), nir_ilt(&b, ix1, in_w))));
         nir_def *sidx1 = nir_iadd(&b, nir_iadd(&b, src_base_el,
                                                nir_imul(&b, nir_iadd(&b, nir_imul(&b, iy1, in_w), ix1), src_stride_x)),
                                   cc);
         nir_def *lv1 = load_f32_or_zero(ok1, srcBuf, sidx1);

         nir_push_else(&b, kk_if);
         nir_def *zf0 = nir_imm_float(&b, 0.0f);
         nir_def *zf1 = nir_imm_float(&b, 0.0f);
         nir_pop_if(&b, kk_if);
         v0_ch[j] = nir_if_phi(&b, lv0, zf0);
         v1_ch[j] = nir_if_phi(&b, lv1, zf1);
      }
      store_a_vec4_lds(a_dst0_byte, nir_vec4(&b, v0_ch[0], v0_ch[1], v0_ch[2], v0_ch[3]));
      store_a_vec4_lds(a_dst1_byte, nir_vec4(&b, v1_ch[0], v1_ch[1], v1_ch[2], v1_ch[3]));

      nir_def *k_b0 = nir_iadd(&b, k0, bk_r0);
      nir_def *kb0_ok = nir_ult(&b, k_b0, k_total);
      nir_def *tap0 = nir_bcsel(&b, kb0_ok, nir_udiv(&b, k_b0, ic), zero_i);
      nir_def *cb0 = nir_bcsel(&b, kb0_ok, nir_isub(&b, k_b0, nir_imul(&b, tap0, ic)), zero_i);
      nir_def *wt_row0 = nir_iadd(&b, nir_iadd(&b, nir_iadd(&b, wt_base_el, nir_imul(&b, tap0, wt_stride_k)),
                                               nir_imul(&b, cb0, wt_stride_ic)),
                                  wg_n_bn);
      nir_def *w0 = load_f32x4_clamped(kb0_ok, wg_n_bn, oc, wtBuf, wt_row0);

      nir_def *k_b1 = nir_iadd(&b, k0, bk_r1);
      nir_def *kb1_ok = nir_ult(&b, k_b1, k_total);
      nir_def *tap1 = nir_bcsel(&b, kb1_ok, nir_udiv(&b, k_b1, ic), zero_i);
      nir_def *cb1 = nir_bcsel(&b, kb1_ok, nir_isub(&b, k_b1, nir_imul(&b, tap1, ic)), zero_i);
      nir_def *wt_row1 = nir_iadd(&b, nir_iadd(&b, nir_iadd(&b, wt_base_el, nir_imul(&b, tap1, wt_stride_k)),
                                               nir_imul(&b, cb1, wt_stride_ic)),
                                  wg_n_bn);
      nir_def *w1 = load_f32x4_clamped(kb1_ok, wg_n_bn, oc, wtBuf, wt_row1);
      store_b_pair_lds(b_dst_byte, w0, w1);

      emit_mma_tile();
      nir_store_var(&b, k0_var, nir_iadd_imm(&b, k0, 16), 1);
      nir_pop_loop(&b, k_loop);
   }

   /* Load epilogue-only push constants AFTER the K-loop so they don't pin VGPRs inside K-loop. */
   nir_def *out_base_el = load_pc(72u);
   nir_def *bias_base_el = biasBuf ? load_pc(76u) : nullptr;
   nir_def *res_base_el = resBuf ? load_pc(80u) : nullptr;
   nir_def *bias_stride_c = biasBuf ? load_pc(84u) : nullptr;
   nir_def *out_stride_c = load_pc(88u);
   nir_def *out_stride_x = load_pc(92u);
   nir_def *out_stride_y = load_pc(96u);
   nir_def *res_stride_c = resBuf ? load_pc(100u) : nullptr;
   nir_def *res_stride_x = resBuf ? load_pc(104u) : nullptr;
   nir_def *res_stride_y = resBuf ? load_pc(108u) : nullptr;

   /* Row-wise vectorized epilogue: reuse shA/shB at offset 0 (4 waves x 1024 B = 4096 B).
    * Each lane owns 1 row (ep_row = lane >> 1) x 8 consecutive channels (ep_col = (lane & 1) * 8),
    * computing m / out_w only twice total (once per rm) and coalescing vec4 stores on unit stride. */
   nir_def *sg_out_byte = nir_ishl_imm(&b, sg, 10u);
   nir_def *ep_row = nir_ushr_imm(&b, lane, 1u);                         /* 0..15 */
   nir_def *ep_col = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1u), 3u);   /* 0 or 8 */
   nir_def *lds_row_byte = nir_iadd(&b, sg_out_byte,
                                    nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, ep_row, 4u), ep_col), 2u));

   nir_def *unit_c = nir_ieq_imm(&b, out_stride_c, 1);
   if (biasBuf) unit_c = nir_iand(&b, unit_c, nir_ieq_imm(&b, bias_stride_c, 1));
   if (resBuf) unit_c = nir_iand(&b, unit_c, nir_ieq_imm(&b, res_stride_c, 1));

   auto apply_epilogue_vec4 = [&](nir_def *v, nir_def *bv, nir_def *rv) -> nir_def * {
      if (key.epilogue == 0u) return v;
      nir_def *bval = nir_fadd(&b, bv, v);
      if (key.epilogue == 1u) return bval;
      if (key.epilogue == 2u) return nir_fmax(&b, bval, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f));
      if (key.epilogue == 3u) {
         return nir_fclamp(&b, bval, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f),
                           nir_imm_vec4(&b, 6.0f, 6.0f, 6.0f, 6.0f));
      }
      if (key.epilogue == 4u) return nir_fadd(&b, bval, rv);
      if (key.epilogue == 5u) return nir_fadd(&b, rv, nir_fmax(&b, bval, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f)));
      /* Epilogue 6: NaN-safe tanh(y) = 1 - 2/(exp2(y*2*log2e)+1) for y <= 10.0. */
      nir_def *half = nir_imm_vec4(&b, 0.5f, 0.5f, 0.5f, 0.5f);
      nir_def *y = nir_fmin(&b, nir_fmul(&b, bval, half), nir_imm_vec4(&b, 10.0f, 10.0f, 10.0f, 10.0f));
      nir_def *e2y = nir_fexp2(&b, nir_fmul(&b, y, nir_imm_vec4(&b, 2.8853900817779268f, 2.8853900817779268f,
                                                                2.8853900817779268f, 2.8853900817779268f)));
      nir_def *one = nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f);
      nir_def *two = nir_imm_vec4(&b, 2.0f, 2.0f, 2.0f, 2.0f);
      nir_def *th = nir_fsub(&b, one, nir_fdiv(&b, two, nir_fadd(&b, e2y, one)));
      return nir_fadd(&b, nir_fmul(&b, th, half), half);
   };

   auto apply_epilogue_scalar = [&](nir_def *val, nir_def *n, nir_def *res_xy) -> nir_def * {
      if (key.epilogue == 0u) return val;
      nir_def *b_idx = nir_iadd(&b, bias_base_el, nir_imul(&b, n, bias_stride_c));
      nir_def *bv = nir_load_ssbo(&b, 1, 32, biasBuf, nir_ishl_imm(&b, b_idx, 2u),
                                  .access = ro_acc, .align_mul = 4);
      nir_def *bval = nir_fadd(&b, bv, val);
      if (key.epilogue == 1u) return bval;
      if (key.epilogue == 2u) return nir_fmax(&b, bval, nir_imm_float(&b, 0.0f));
      if (key.epilogue == 3u) return nir_fclamp(&b, bval, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 6.0f));
      if (key.epilogue == 4u || key.epilogue == 5u) {
         nir_def *r_idx = nir_iadd(&b, res_xy, nir_imul(&b, n, res_stride_c));
         nir_def *rv = nir_load_ssbo(&b, 1, 32, resBuf, nir_ishl_imm(&b, r_idx, 2u),
                                     .access = ro_acc, .align_mul = 4);
         if (key.epilogue == 4u) return nir_fadd(&b, bval, rv);
         return nir_fadd(&b, rv, nir_fmax(&b, bval, nir_imm_float(&b, 0.0f)));
      }
      nir_def *half = nir_imm_float(&b, 0.5f);
      nir_def *y = nir_fmin(&b, nir_fmul(&b, bval, half), nir_imm_float(&b, 10.0f));
      nir_def *e2y = nir_fexp2(&b, nir_fmul(&b, y, nir_imm_float(&b, 2.8853900817779268f)));
      nir_def *th = nir_fsub(&b, nir_imm_float(&b, 1.0f),
                             nir_fdiv(&b, nir_imm_float(&b, 2.0f),
                                      nir_fadd(&b, e2y, nir_imm_float(&b, 1.0f))));
      return nir_fadd(&b, nir_fmul(&b, th, half), half);
   };

   for (uint32_t rm = 0u; rm < 2u; ++rm) {
      nir_def *m = nir_iadd(&b, wg_m, nir_iadd(&b, nir_iadd_imm(&b, sg_m, static_cast<int>(rm * 16u)), ep_row));
      nir_def *m_ok = nir_ult(&b, m, m_total);
      nir_def *oy = nir_udiv(&b, m, out_w);
      nir_def *ox = nir_isub(&b, m, nir_imul(&b, oy, out_w));
      nir_def *out_xy = nir_iadd(&b, out_base_el,
                                 nir_iadd(&b, nir_imul(&b, ox, out_stride_x), nir_imul(&b, oy, out_stride_y)));
      nir_def *res_xy = resBuf ? nir_iadd(&b, res_base_el,
                                          nir_iadd(&b, nir_imul(&b, ox, res_stride_x), nir_imul(&b, oy, res_stride_y)))
                               : nullptr;

      for (uint32_t rn = 0u; rn < 2u; ++rn) {
         nir_deref_instr *dc = nir_build_deref_var(&b, acc[rm][rn]);
         nir_deref_instr *dst_lds = nir_build_deref_cast(&b, sg_out_byte, nir_var_mem_shared,
                                                         glsl_float_type(), 4u);
         nir_cmat_store(&b, &dst_lds->def, &dc->def, nir_imm_int(&b, 16),
                        .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
         meta_emit_sg_shared_barrier(b);

         nir_def *v0 = nir_load_shared(&b, 4, 32, lds_row_byte, .align_mul = 16);
         nir_def *v1 = nir_load_shared(&b, 4, 32, nir_iadd_imm(&b, lds_row_byte, 16), .align_mul = 16);
         nir_def *n0 = nir_iadd(&b, wg_n, nir_iadd(&b, nir_iadd_imm(&b, sg_n, static_cast<int>(rn * 16u)), ep_col));

         nir_def *vec_ok = nir_iand(&b, unit_c, nir_iand(&b, m_ok, nir_ult(&b, nir_iadd_imm(&b, n0, 7), oc)));
         nir_if *vif = nir_push_if(&b, vec_ok);
         {
            nir_def *b0 = nullptr, *b1 = nullptr, *r0 = nullptr, *r1 = nullptr;
            if (biasBuf) {
               nir_def *b_el = nir_iadd(&b, bias_base_el, n0);
               b0 = nir_load_ssbo(&b, 4, 32, biasBuf, nir_ishl_imm(&b, b_el, 2u), .access = ro_acc, .align_mul = 4);
               b1 = nir_load_ssbo(&b, 4, 32, biasBuf, nir_ishl_imm(&b, nir_iadd_imm(&b, b_el, 4), 2u),
                                  .access = ro_acc, .align_mul = 4);
            }
            if (resBuf) {
               nir_def *r_el = nir_iadd(&b, res_xy, n0);
               r0 = nir_load_ssbo(&b, 4, 32, resBuf, nir_ishl_imm(&b, r_el, 2u), .access = ro_acc, .align_mul = 4);
               r1 = nir_load_ssbo(&b, 4, 32, resBuf, nir_ishl_imm(&b, nir_iadd_imm(&b, r_el, 4), 2u),
                                  .access = ro_acc, .align_mul = 4);
            }
            nir_def *o0 = apply_epilogue_vec4(v0, b0, r0);
            nir_def *o1 = apply_epilogue_vec4(v1, b1, r1);
            nir_def *dst_el = nir_iadd(&b, out_xy, n0);
            nir_store_ssbo(&b, o0, outBuf, nir_ishl_imm(&b, dst_el, 2u), .write_mask = 0xF, .align_mul = 4);
            nir_store_ssbo(&b, o1, outBuf, nir_ishl_imm(&b, nir_iadd_imm(&b, dst_el, 4), 2u),
                           .write_mask = 0xF, .align_mul = 4);
         }
         nir_push_else(&b, vif);
         {
            nir_if *mif = nir_push_if(&b, nir_iand(&b, m_ok, nir_ult(&b, n0, oc)));
            for (uint32_t j = 0u; j < 8u; ++j) {
               nir_def *nj = nir_iadd_imm(&b, n0, static_cast<int>(j));
               nir_def *vj = nir_channel(&b, (j < 4u) ? v0 : v1, j & 3u);
               nir_if *nif = nir_push_if(&b, nir_ult(&b, nj, oc));
               nir_def *ov = apply_epilogue_scalar(vj, nj, res_xy);
               nir_def *dst_idx = nir_iadd(&b, out_xy, nir_imul(&b, nj, out_stride_c));
               nir_store_ssbo(&b, ov, outBuf, nir_ishl_imm(&b, dst_idx, 2u), .write_mask = 1, .align_mul = 4);
               nir_pop_if(&b, nif);
            }
            nir_pop_if(&b, mif);
         }
         nir_pop_if(&b, vif);

         if (!(rm == 1u && rn == 1u))
            meta_emit_sg_shared_barrier(b);
      }
   }
   return b.shader;
}

gm_aco_compiled_shader
gm_meta_compile_mps_nhwc_conv2d_wmma(enum radeon_family family,
                                     const gm_mps_nhwc_conv2d_wmma_key &key,
                                     const gm_meta_compile_options &opts)
{
   struct radeon_info rad_info = {};
   nir_shader_compiler_options nir_opts = {};
   if (!gm_mesa_init_gfx12_target(family, &rad_info, &nir_opts)) {
      gm_aco_compiled_shader err;
      err.error = "unsupported GFX12 family";
      return err;
   }
   nir_shader *nir = gm_meta_build_mps_nhwc_conv2d_wmma_nir(&nir_opts, key);
   if (!nir) {
      gm_aco_compiled_shader err;
      err.error = "invalid MPS NHWC Conv2D WMMA key";
      return err;
   }
   gm_aco_compute_compile_options copts;
   copts.family = family;
   copts.requires_simdgroup_32 = true;
   copts.enable_inline_buffer_sgprs = true;
   copts.record_asm = opts.record_asm;
   copts.record_ir = opts.record_ir;
   gm_aco_compiled_shader res = gm_mesa_compile_compute_nir_gfx12(nir, &rad_info, copts);
   ralloc_free(nir);
   return res;
}
