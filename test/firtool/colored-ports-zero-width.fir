; RUN: rm -rf %t
; RUN: firtool %s -split-verilog -o %t
; RUN: ls %t | FileCheck %s --check-prefix=FILES
; RUN: FileCheck %s --check-prefix=LAYER --input-file=%t/Leaf_Test.sv

; EXPERIMENTAL.  A zero-width colored input of a public module gets no
; reference ABI macro, and so no ref_Leaf.sv: zero width carries nothing, and
; the reader in the layer sees a constant zero.  This pins the ABI as it
; stands.

; FILES-NOT: ref_Leaf.sv

; LAYER: $fwrite({{.*}}"cfg = %d", 1'h0);

FIRRTL version 7.0.0
circuit Leaf:
  layer Test, bind:

  public module Leaf:
    input clock : Clock
    input c : UInt<1>
    input cfg : UInt<0> color Test

    layerblock Test:
      printf(clock, c, "cfg = %d", cfg)
