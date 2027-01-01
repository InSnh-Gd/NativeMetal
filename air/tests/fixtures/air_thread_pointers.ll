; Apple metal output style: pointers to thread variables kept inside untyped thread storage, and an
; indexed array of constexpr samplers.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%struct.Storage = type { [512 x i32] }
%struct.sampler = type { ptr addrspace(2) }
%struct.samplers = type { [3 x %struct.sampler] }

@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 34901797601018002, i64 0], align 8
@__air_sampler_state.1 = internal addrspace(2) constant [2 x i64] [i64 34901797601017929, i64 0], align 8
@__air_sampler_state.2 = internal addrspace(2) constant [2 x i64] [i64 34901797601017856, i64 0], align 8
@samplers = internal unnamed_addr addrspace(2) constant %struct.samplers { [3 x %struct.sampler] [%struct.sampler { ptr addrspace(2) @__air_sampler_state }, %struct.sampler { ptr addrspace(2) @__air_sampler_state.1 }, %struct.sampler { ptr addrspace(2) @__air_sampler_state.2 }] }, align 8

; Reads and then writes through the pointer stored at slot %at.
define internal fastcc i32 @through(ptr %storage, i32 %at, i32 %value) unnamed_addr #0 {
entry:
  %offset = zext i32 %at to i64
  %slot = getelementptr inbounds i8, ptr %storage, i64 %offset
  %p = load ptr, ptr %slot, align 8
  %null = icmp eq ptr %p, null
  br i1 %null, label %done, label %use

use:
  %old = load i32, ptr %p, align 4
  store i32 %value, ptr %p, align 4
  br label %done

done:
  %result = phi i32 [ -1, %entry ], [ %old, %use ]
  ret i32 %result
}

define void @thread_pointers(ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %out, i32 noundef %tid) local_unnamed_addr #0 {
entry:
  %storage = alloca %struct.Storage, align 8
  %other = alloca [4 x i32], align 4
  %t = zext i32 %tid to i64
  ; a value at a place that depends on the thread, and one in another variable
  %a = getelementptr inbounds i32, ptr %storage, i64 %t
  store i32 100, ptr %a, align 4
  %b = getelementptr inbounds [4 x i32], ptr %other, i64 0, i64 %t
  store i32 200, ptr %b, align 4
  ; three pointer slots from byte 1024: the storage itself, the other variable, null
  %at = shl i32 %tid, 5
  %at.a = add i32 %at, 1024
  %at.b = add i32 %at, 1032
  %at.n = add i32 %at, 1040
  %at.c = add i32 %at, 1048
  %off.a = zext i32 %at.a to i64
  %off.b = zext i32 %at.b to i64
  %off.n = zext i32 %at.n to i64
  %off.c = zext i32 %at.c to i64
  %slot.a = getelementptr inbounds i8, ptr %storage, i64 %off.a
  %slot.b = getelementptr inbounds i8, ptr %storage, i64 %off.b
  %slot.n = getelementptr inbounds i8, ptr %storage, i64 %off.n
  %slot.c = getelementptr inbounds i8, ptr %storage, i64 %off.c
  store ptr %a, ptr %slot.a, align 8
  store ptr %b, ptr %slot.b, align 8
  store ptr null, ptr %slot.n, align 8
  ; a copy as plain data keeps the pointer
  %raw = load i64, ptr %slot.b, align 8
  store i64 %raw, ptr %slot.c, align 8
  %r0 = call fastcc i32 @through(ptr %storage, i32 %at.a, i32 101)
  %r1 = call fastcc i32 @through(ptr %storage, i32 %at.b, i32 201)
  %r2 = call fastcc i32 @through(ptr %storage, i32 %at.n, i32 301)
  %r3 = call fastcc i32 @through(ptr %storage, i32 %at.c, i32 202)
  %r4 = load i32, ptr %a, align 4
  %r5 = load i32, ptr %b, align 4
  %base = mul i32 %tid, 6
  %i0 = zext i32 %base to i64
  %d0 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %i0
  store i32 %r0, ptr addrspace(1) %d0, align 4
  %d1 = getelementptr inbounds i32, ptr addrspace(1) %d0, i64 1
  store i32 %r1, ptr addrspace(1) %d1, align 4
  %d2 = getelementptr inbounds i32, ptr addrspace(1) %d0, i64 2
  store i32 %r2, ptr addrspace(1) %d2, align 4
  %d3 = getelementptr inbounds i32, ptr addrspace(1) %d0, i64 3
  store i32 %r3, ptr addrspace(1) %d3, align 4
  %d4 = getelementptr inbounds i32, ptr addrspace(1) %d0, i64 4
  store i32 %r4, ptr addrspace(1) %d4, align 4
  %d5 = getelementptr inbounds i32, ptr addrspace(1) %d0, i64 5
  store i32 %r5, ptr addrspace(1) %d5, align 4
  ret void
}

define void @sampler_array(ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %out, ptr addrspace(1) %tex, i32 noundef %tid) local_unnamed_addr #0 {
entry:
  %i = urem i32 %tid, 3
  %index = zext i32 %i to i64
  %at = getelementptr inbounds %struct.samplers, ptr addrspace(2) @samplers, i64 0, i32 0, i64 %index, i32 0
  %sampler = load ptr addrspace(2), ptr addrspace(2) %at, align 8
  %r = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none) %tex, ptr addrspace(2) readonly captures(none) %sampler, <2 x float> splat (float 1.250000e+00), i1 true, <2 x i32> zeroinitializer, i1 false, float 0.000000e+00, float 0.000000e+00, i32 0)
  %color = extractvalue { <4 x float>, i8 } %r, 0
  %t = zext i32 %tid to i64
  %d = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %t
  store <4 x float> %color, ptr addrspace(1) %d, align 16
  ret void
}

declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) readonly captures(none), ptr addrspace(2) readonly captures(none), <2 x float>, i1, <2 x i32>, i1, float, float, i32) local_unnamed_addr #1

attributes #0 = { convergent nounwind "no-builtins" }
attributes #1 = { convergent nounwind willreturn memory(argmem: read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7}
!llvm.ident = !{!8}
!air.version = !{!9}
!air.language_version = !{!10}
!air.compile_options = !{!11, !12, !13}
!air.kernel = !{!14, !19}
!air.sampler_states = !{!24, !25, !26}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{i32 7, !"air.max_device_buffers", i32 31}
!3 = !{i32 7, !"air.max_constant_buffers", i32 31}
!4 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!5 = !{i32 7, !"air.max_textures", i32 128}
!6 = !{i32 7, !"air.max_read_write_textures", i32 8}
!7 = !{i32 7, !"air.max_samplers", i32 16}
!8 = !{!"Apple metal version 32023.886 (metalfe-32023.886.1)"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
!11 = !{!"air.compile.denorms_disable"}
!12 = !{!"air.compile.fast_math_enable"}
!13 = !{!"air.compile.framebuffer_fetch_enable"}
!14 = !{ptr @thread_pointers, !15, !16}
!15 = !{}
!16 = !{!17, !18}
!17 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!18 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!19 = !{ptr @sampler_array, !15, !20}
!20 = !{!21, !22, !23}
!21 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!22 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!23 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!24 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
!25 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state.1}
!26 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state.2}
