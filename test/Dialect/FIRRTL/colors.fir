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

  ; A probe of colored data is a colored probe, the same type as a probe with
  ; the color in its layer.  It is emitted in the spec's layer spelling when
  ; the data is otherwise uncolored, and with colors on the leaves otherwise.
  ; CHECK-LABEL: firrtl.module private @Probes
  ; CHECK-SAME: out %p: !firrtl.probe<uint<8>, @DV>
  ; CHECK-SAME: out %q: !firrtl.probe<uint<8>, @DV>
  ; CHECK-SAME: out %r: !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV::@Trace>>, @DV>
  ; CHECK-SAME: out %s: !firrtl.probe<bundle<a: uint<8>, b: uint<8>>, @DV>
  ; FIR: output p : Probe<UInt<8>, DV>
  ; FIR: output q : Probe<UInt<8>, DV>
  ; FIR: output r : Probe<{ a : UInt<8> color DV, b : UInt<8> color DV.Trace }>
  ; FIR: output s : Probe<{ a : UInt<8>, b : UInt<8> }, DV>
  module Probes:
    output p : Probe<UInt<8> color DV>
    output q : Probe<UInt<8>, DV>
    output r : Probe<{ a : UInt<8> color DV, b : UInt<8> color DV.Trace }>
    output s : Probe<{ a : UInt<8>, b : UInt<8> color DV }, DV>
    wire w : UInt<8> color DV
    invalidate w
    ; CHECK: firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
    define p = probe(w)
    define q = probe(w)
    wire x : { a : UInt<8> color DV, b : UInt<8> color DV.Trace }
    invalidate x
    define r = probe(x)
    layerblock DV :
      wire y : { a : UInt<8>, b : UInt<8> }
      invalidate y
      define s = probe(y)

  ; A selected element keeps exactly its own colors, whatever the shape of the
  ; bundle it came from.
  ; A dynamic index reaches every leaf of what it selects.
  ; CHECK-LABEL: firrtl.module private @Selection
  ; CHECK-DAG: firrtl.subfield %{{.+}}[pc] : !firrtl.bundle<op: uint<5>, pc: uint<7>>
  ; CHECK-DAG: firrtl.subfield %{{.+}}[a] : !firrtl.bundle<b: uint<1>, a: uint<1>>
  ; CHECK-DAG: firrtl.subfield %{{.+}}[q] : !firrtl.bundle<p: uint<1>, q: uint<1>>
  ; CHECK: firrtl.matchingconnect %o0, %{{.+}} : !firrtl.uint<7>
  ; CHECK: firrtl.matchingconnect %o1, %{{.+}} : !firrtl.uint<1>
  ; CHECK: firrtl.matchingconnect %o2, %{{.+}} : !firrtl.uint<1>
  ; CHECK: firrtl.subaccess %v[%j]
  ; CHECK: firrtl.subfield %{{.+}}[pc] : !firrtl.bundle<op: uint<5>, pc: uint<7>>
  ; CHECK: firrtl.matchingconnect %o3, %{{.+}} : !firrtl.uint<7>
  ; CHECK: firrtl.subaccess %v[%cj]
  ; CHECK: firrtl.subfield %{{.+}}[pc] : !firrtl.bundle<op: colored<uint<5>, @DV>, pc: colored<uint<7>, @DV>>
  ; CHECK: firrtl.matchingconnect %o4, %{{.+}} : !firrtl.colored<uint<7>, @DV>
  module Selection:
    input i : { inst : { op : UInt<5>, pc : UInt<7> }, gid : UInt<32> color DV }
    input r : { a : { b : UInt<1>, a : UInt<1> }, b : UInt<1> color DV }
    input w : { s : { p : UInt<1>, q : UInt<1> color DV }[2], x : { s : { p : UInt<1>, q : UInt<1> }[2], t : UInt<1> } }
    input v : { inst : { op : UInt<5>, pc : UInt<7> }, gid : UInt<32> color DV }[2]
    input j : UInt<1>
    input cj : UInt<1> color DV
    output o0 : UInt<7>
    output o1 : UInt<1>
    output o2 : UInt<1>
    output o3 : UInt<7>
    output o4 : UInt<7> color DV
    connect o0, i.inst.pc
    connect o1, r.a.a
    connect o2, w.x.s[0].q
    connect o3, v[j].inst.pc
    connect o4, v[cj].inst.pc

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

  ; A memory port's address, enable and clock serve every leaf of the data, so
  ; they carry the floor color of the data.  The data and the mask keep each
  ; leaf's own color.
  ; CHECK-LABEL: firrtl.module private @Memories
  ; CHECK: firrtl.mem {{.*}} name = "m"
  ; CHECK-SAME: !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data: bundle<op: uint<5>, gid: colored<uint<32>, @Debug>>, mask: bundle<op: uint<1>, gid: colored<uint<1>, @Debug>>>
  ; CHECK: firrtl.mem {{.*}} name = "g"
  ; CHECK-SAME: !firrtl.bundle<addr: colored<uint<2>, @Debug>, en: colored<uint<1>, @Debug>, clk: colored<clock, @Debug>, data: colored<uint<32>, @Debug>, mask: colored<uint<1>, @Debug>>
  ; FIR: data-type => { op : UInt<5>, gid : UInt<32> color Debug }
  module Memories:
    input clock : Clock
    input a : UInt<2>
    input in : { op : UInt<5>, gid : UInt<32> color Debug }
    mem m :
      data-type => { op : UInt<5>, gid : UInt<32> color Debug }
      depth => 4
      read-latency => 1
      write-latency => 1
      writer => w
      read-under-write => undefined
    connect m.w.addr, a
    connect m.w.en, UInt<1>(1)
    connect m.w.clk, clock
    connect m.w.data, in
    connect m.w.mask.op, UInt<1>(1)
    connect m.w.mask.gid, UInt<1>(1)

    ; So a memory whose data has one color may be addressed by hardware of
    ; that color.
    wire ga : UInt<2> color Debug
    connect ga, a
    mem g :
      data-type => UInt<32> color Debug
      depth => 4
      read-latency => 1
      write-latency => 1
      writer => w
      read-under-write => undefined
    connect g.w.addr, ga
    connect g.w.en, UInt<1>(1)
    connect g.w.clk, clock
    connect g.w.data, in.gid
    connect g.w.mask, UInt<1>(1)
