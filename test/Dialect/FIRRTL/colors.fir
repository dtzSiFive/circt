; RUN: circt-translate -import-firrtl -verify-diagnostics %s | circt-opt | FileCheck %s
; RUN: circt-translate -import-firrtl %s | circt-translate --export-firrtl | FileCheck %s --check-prefix=FIR

FIRRTL version 7.0.0
circuit Test:
  layer Debug, bind:
  layer DV, bind:
    layer Trace, bind:

  ; CHECK-LABEL: firrtl.module @Test
  ; CHECK-SAME: in %in: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  ; CHECK-SAME: out %out: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  ; FIR: input in : { opcode : UInt<7>, globalId : UInt<128> color Debug }
  public module Test:
    input clock : Clock
    input in : { opcode : UInt<7>, globalId : UInt<128> color Debug }
    output out : { opcode : UInt<7>, globalId : UInt<128> color Debug }

    ; A single connect carrying both an uncolored and a colored field.
    connect out, in

    ; A color on a nested layer, spelled with a dot as a probe's layer is.
    ; CHECK: !firrtl.bundle<v: colored<uint<8>, @DV::@Trace>>
    ; FIR: wire t : { v : UInt<8> color DV.Trace }
    wire t : { v : UInt<8> color DV.Trace }

    ; CHECK: !firrtl.bundle<v flip: colored<uint<8>, @DV>>
    wire f : { flip v : UInt<8> color DV }

    ; A color on a ground type, which representation A could not spell at all.
    ; CHECK: %g = firrtl.wire {{.*}} : !firrtl.colored<uint<8>, @DV>
    ; FIR: wire g : UInt<8> color DV
    wire g : UInt<8> color DV

    ; A color written on an aggregate sinks into its leaves, so what comes back
    ; out is the per-leaf spelling.
    ; CHECK: %agg = firrtl.wire {{.*}} : !firrtl.bundle<a: colored<uint<8>, @DV>, b: colored<uint<4>, @DV>>
    ; FIR: wire agg : { a : UInt<8> color DV, b : UInt<4> color DV }
    wire agg : { a : UInt<8>, b : UInt<4> } color DV

    ; A vector is homogeneous, so coloring the vector and coloring its element
    ; are the same type.
    ; CHECK: %vec = firrtl.wire {{.*}} : !firrtl.vector<colored<uint<8>, @DV>, 4>
    ; FIR: wire vec : UInt<8> color DV[4]
    wire vec : UInt<8>[4] color DV
    ; CHECK: %vec2 = firrtl.wire {{.*}} : !firrtl.vector<colored<uint<8>, @DV>, 4>
    wire vec2 : UInt<8> color DV[4]

    ; An expression carries the join of its operands' colors.
    ; CHECK: firrtl.add {{.*}} -> !firrtl.colored<uint<9>, @DV>
    node sum = add(g, in.opcode)

    invalidate t
    invalidate f
    invalidate g
    invalidate agg
    invalidate vec
    invalidate vec2

  ; A source wider than a colored sink is truncated as what it is, and gains
  ; the color at the connect.
  ; CHECK-LABEL: firrtl.module private @Truncate
  ; CHECK: %[[SUM:.+]] = firrtl.add %a, %b
  ; CHECK: %[[TAIL:.+]] = firrtl.tail %[[SUM]], 1 : (!firrtl.uint<9>) -> !firrtl.uint<8>
  ; CHECK: firrtl.connect %s, %[[TAIL]] : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  module Truncate:
    input a : UInt<8>
    input b : UInt<8>
    wire s : UInt<8> color DV
    connect s, add(a, b)

  ; So is a reset cast, which InferResets drops.
  ; CHECK-LABEL: firrtl.module private @ResetCast
  ; CHECK: %[[CAST:.+]] = firrtl.resetCast %a : (!firrtl.asyncreset) -> !firrtl.reset
  ; CHECK: firrtl.connect %r, %[[CAST]] : !firrtl.colored<reset, @DV>, !firrtl.reset
  module ResetCast:
    input a : AsyncReset
    wire r : Reset color DV
    connect r, a

  ; A type with no leaf has nowhere to carry a color, so it is uncolored
  ; however it is written.
  ; CHECK-LABEL: firrtl.module private @Leafless
  ; CHECK: %b = firrtl.wire interesting_name : !firrtl.bundle<>
  ; CHECK: %v = firrtl.wire interesting_name : !firrtl.vector<uint<1>, 0>
  ; CHECK: %u = firrtl.wire interesting_name : !firrtl.vector<uint<1>, 0>
  module Leafless:
    wire b : { } color DV
    wire v : UInt<1>[0] color DV
    wire u : UInt<1> color DV [0]
    invalidate b
    invalidate v
    invalidate u
