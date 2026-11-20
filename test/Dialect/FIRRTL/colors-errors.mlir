// RUN: circt-opt %s -split-input-file -verify-diagnostics

// A color must name a layer that exists.
firrtl.circuit "Test" {
  firrtl.module @Test() {
    // expected-error @below {{is colored with layer '@Nope', but this layer was not defined}}
    %w = firrtl.wire : !firrtl.colored<uint<8>, @Nope>
  }
}

// -----

// A color must name a layer, not some other symbol.
firrtl.circuit "Test" {
  // expected-note @below {{symbol refers to this op}}
  firrtl.module @Other() {}
  firrtl.module @Test() {
    // expected-error @below {{is colored with '@Other', but that symbol does not refer to a 'firrtl.layer' op}}
    %w = firrtl.wire : !firrtl.bundle<v: colored<uint<8>, @Other>>
  }
}

// -----

// Port colors are checked too.
firrtl.circuit "Test" {
  firrtl.module @Test() {}
  // expected-error @below {{port 'p' is colored with layer '@Nope', but this layer was not defined}}
  firrtl.module @Bad(in %p: !firrtl.bundle<v: colored<uint<8>, @Nope>>) {}
}

// -----

// Gain-only: a colored source may not drive an uncolored destination.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-note @below {{destination "out" is declared here}}
  firrtl.module @Test(out %out: !firrtl.uint<8>) {
    // expected-note @below {{source "w" is declared here}}
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{connection loses layer color: source "w" is colored @DV but destination "out" is uncolored}}
    firrtl.connect %out, %w : !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>
  }
}

// -----

// Gain-only: a descendant color may not drive an ancestor color.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }
  firrtl.module @Test() {
    // expected-note @below {{destination "a" is declared here}}
    %a = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-note @below {{source "b" is declared here}}
    %b = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    // expected-error @below {{connection loses layer color: source "b" is colored @DV::@Trace but destination "a" is colored @DV}}
    firrtl.connect %a, %b : !firrtl.colored<uint<8>, @DV>, !firrtl.colored<uint<8>, @DV::@Trace>
  }
}

// -----

// Sibling colors are incomparable: neither direction is a gain.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }
  firrtl.module @Test() {
    // expected-note @below {{destination "a" is declared here}}
    %a = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    // expected-note @below {{source "b" is declared here}}
    %b = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Perf>
    // expected-error @below {{connection loses layer color: source "b" is colored @DV::@Perf but destination "a" is colored @DV::@Trace}}
    firrtl.connect %a, %b : !firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.colored<uint<8>, @DV::@Perf>
  }
}

// -----

// A whole-aggregate connect is checked leaf by leaf, and the diagnostic names
// the field that loses the color.
firrtl.circuit "Test" {
  firrtl.layer @Debug bind {}
  firrtl.module @Test() {
    // expected-note @below {{source "a.globalId" is declared here}}
    %a = firrtl.wire : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    // expected-note @below {{destination "b.globalId" is declared here}}
    %b = firrtl.wire : !firrtl.bundle<opcode: uint<7>, globalId: uint<128>>
    // expected-error @below {{connection loses layer color: source "a.globalId" is colored @Debug but destination "b.globalId" is uncolored}}
    firrtl.connect %b, %a : !firrtl.bundle<opcode: uint<7>, globalId: uint<128>>, !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  }
}

// -----

// A flipped field flows the other way, so the loss is on the other side.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    // expected-note @below {{source "a.v" is declared here}}
    %a = firrtl.wire : !firrtl.bundle<v flip: colored<uint<8>, @DV>>
    // expected-note @below {{destination "b.v" is declared here}}
    %b = firrtl.wire : !firrtl.bundle<v flip: uint<8>>
    // expected-error @below {{connection loses layer color: source "a.v" is colored @DV but destination "b.v" is uncolored}}
    firrtl.connect %a, %b : !firrtl.bundle<v flip: colored<uint<8>, @DV>>, !firrtl.bundle<v flip: uint<8>>
  }
}

// -----

// Combining sibling colors in an expression has no meaning: the layer
// hierarchy is a tree, so the two colors have no join.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }
  firrtl.module @Test() {
    // expected-note @below {{"t" is declared here}}
    %t = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    // expected-note @below {{"p" is declared here}}
    %p = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Perf>
    // expected-error @below {{cannot combine "t" colored @DV::@Trace with "p" colored @DV::@Perf: the layer hierarchy is a tree, so these colors have no join}}
    // expected-error @below {{failed to infer returned types}}
    %sum = firrtl.add %t, %p : (!firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.colored<uint<8>, @DV::@Perf>) -> !firrtl.colored<uint<9>, @DV::@Trace>
  }
}

// -----

// A connect under a colored 'when' only happens where that condition exists,
// so the condition's color is part of what the connect drives.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-note @below {{destination "out" is declared here}}
  firrtl.module @Test(in %x: !firrtl.uint<8>, out %out: !firrtl.uint<8>) {
    %en = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // expected-note @below {{the 'when' is here}}
    firrtl.when %en : !firrtl.colored<uint<1>, @DV> {
      // expected-error @below {{connection loses layer color: the connect is under the 'when' condition "en" colored @DV but destination "out" is uncolored}}
      firrtl.connect %out, %x : !firrtl.uint<8>, !firrtl.uint<8>
    }
  }
}

// -----

// A color written on an aggregate is incomparable with a sibling color already
// on one of its leaves.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }
  firrtl.module @Test() {
    // expected-error @below {{layer color is incomparable with the color of a leaf of this type}}
    %w = firrtl.wire : !firrtl.colored<bundle<v: colored<uint<8>, @DV::@Trace>>, @DV::@Perf>
  }
}

// -----

// A register exists only where its clock exists, so it must be declared at
// least as colored as its clock.  The connects here are all legal; the loss is
// on the clock operand, which no connect sees.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %d: !firrtl.uint<8>, out %out: !firrtl.uint<8>) {
    %clk = firrtl.wire : !firrtl.colored<clock, @DV>
    // expected-error @below {{is clocked by a value colored @DV, but the register is uncolored: a register must be declared at least as colored as its clock}}
    %r = firrtl.reg %clk : !firrtl.colored<clock, @DV>, !firrtl.uint<8>
    firrtl.connect %r, %d : !firrtl.uint<8>, !firrtl.uint<8>
    firrtl.connect %out, %r : !firrtl.uint<8>, !firrtl.uint<8>
  }
}

// -----

// The reset value flows into the register, so it may gain color and never lose
// it, exactly as if it were connected.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %clk: !firrtl.clock, in %rst: !firrtl.uint<1>, in %d: !firrtl.uint<8>, out %out: !firrtl.uint<8>) {
    // expected-note @below {{reset value "rv" is declared here}}
    %rv = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{reset value loses layer color: reset value "rv" is colored @DV but register "r" is uncolored}}
    %r = firrtl.regreset %clk, %rst, %rv : !firrtl.clock, !firrtl.uint<1>, !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.connect %r, %d : !firrtl.uint<8>, !firrtl.uint<8>
    firrtl.connect %out, %r : !firrtl.uint<8>, !firrtl.uint<8>
  }
}

// -----

// The reset signal gates the register's existence the way the clock does.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %clk: !firrtl.clock, in %rv: !firrtl.uint<8>) {
    %rst = firrtl.wire : !firrtl.colored<asyncreset, @DV>
    // expected-error @below {{is reset by a value colored @DV, but the register is uncolored: a register must be declared at least as colored as its reset}}
    %r = firrtl.regreset %clk, %rst, %rv : !firrtl.clock, !firrtl.colored<asyncreset, @DV>, !firrtl.uint<8>, !firrtl.uint<8>
  }
}

// -----

// The clock gates every leaf of an aggregate register, and the diagnostic names
// the leaf that is not colored enough.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %clk = firrtl.wire : !firrtl.colored<clock, @DV>
    // expected-error @below {{is clocked by a value colored @DV, but field 'a' of the register is uncolored}}
    %r = firrtl.reg %clk : !firrtl.colored<clock, @DV>, !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
  }
}

// -----

// A clock colored with a descendant layer exists in fewer builds than a
// register colored with its ancestor.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }
  firrtl.module @Test() {
    %clk = firrtl.wire : !firrtl.colored<clock, @DV::@Trace>
    // expected-error @below {{is clocked by a value colored @DV::@Trace, but the register is colored @DV: a register must be declared at least as colored as its clock}}
    %r = firrtl.reg %clk : !firrtl.colored<clock, @DV::@Trace>, !firrtl.colored<uint<8>, @DV>
  }
}

// -----

// A clock and a reset of sibling colors leave the register no color to be
// declared at, since the layer hierarchy is a tree.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }
  firrtl.module @Test(in %rv: !firrtl.uint<8>) {
    %clk = firrtl.wire : !firrtl.colored<clock, @DV::@Trace>
    %rst = firrtl.wire : !firrtl.colored<uint<1>, @DV::@Perf>
    // expected-error @below {{is reset by a value colored @DV::@Perf, but the register is colored @DV::@Trace}}
    %r = firrtl.regreset %clk, %rst, %rv : !firrtl.colored<clock, @DV::@Trace>, !firrtl.colored<uint<1>, @DV::@Perf>, !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV::@Trace>
  }
}

// -----

// The reset value is checked leaf by leaf against a partially colored
// register.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %clk: !firrtl.clock, in %rst: !firrtl.uint<1>) {
    // expected-note @below {{reset value "rv.a" is declared here}}
    %rv = firrtl.wire : !firrtl.colored<bundle<a: uint<8>, b: uint<8>>, @DV>
    // expected-error @below {{reset value loses layer color: reset value "rv.a" is colored @DV but register "r.a" is uncolored}}
    %r = firrtl.regreset %clk, %rst, %rv : !firrtl.clock, !firrtl.uint<1>, !firrtl.bundle<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>, !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
  }
}

// -----

// A color is a property of the leaf type, not of the name the type is spelled
// with, so a colored clock behind a type alias still gates the register.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %clk = firrtl.wire : !firrtl.alias<DVClock, colored<clock, @DV>>
    // expected-error @below {{is clocked by a value colored @DV, but the register is uncolored}}
    %r = firrtl.reg %clk : !firrtl.alias<DVClock, colored<clock, @DV>>, !firrtl.uint<8>
  }
}

// -----

// A node's type is its input's type, so a node cannot be declared less colored
// than the value it names.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{failed to verify that all of {input, result} have same type}}
    %n = "firrtl.node"(%w) <{annotations = [], name = "n", nameKind = #firrtl<name_kind interesting_name>}> : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.uint<8>
  }
}

// -----

// A memory's address, enable and clock are fields of its port types, which carry
// the floor color of its data, here none, so a colored address into one is an
// ordinary color-losing connect.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    // expected-note @below {{source "addr" is declared here}}
    %addr = firrtl.wire : !firrtl.colored<uint<2>, @DV>
    // expected-note @below {{destination "m.r.addr" is declared here}}
    %m_r = firrtl.mem Undefined {depth = 4 : i64, name = "m", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: uint<8>>
    %m_r_addr = firrtl.subfield %m_r[addr] : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: uint<8>>
    // expected-error @below {{connection loses layer color: source "addr" is colored @DV but destination "m.r.addr" is uncolored}}
    firrtl.connect %m_r_addr, %addr : !firrtl.uint<2>, !firrtl.colored<uint<2>, @DV>
  }
}

// -----

// An op that spells its own result type does not get the join of its operands'
// colors from type inference, so it may not spell a result that drops one.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(out %out: !firrtl.uint<8>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %b = firrtl.bitcast %w : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.uint<8>
    firrtl.connect %out, %b : !firrtl.uint<8>, !firrtl.uint<8>
  }
}

// -----

// A bitcast collapses every leaf into its result, so the result needs the
// color of the most colored leaf.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %b = firrtl.bitcast %w : (!firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>) -> !firrtl.uint<8>
  }
}

// -----

// The diagnostic names the leaf of an aggregate result that is not colored
// enough.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but field 'a' of the result is uncolored}}
    %b = firrtl.bitcast %w : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>
  }
}

// -----

// A generic intrinsic spells its result type, and so does the FIR text it
// comes from.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %en: !firrtl.uint<1>) {
    %c = firrtl.wire : !firrtl.colored<clock, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %g = firrtl.int.generic "circt_clock_gate" %c, %en : (!firrtl.colored<clock, @DV>, !firrtl.uint<1>) -> !firrtl.clock
  }
}

// -----

// A clock gate's result type is always an uncolored clock, so it cannot gate a
// colored clock.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %en: !firrtl.uint<1>) {
    %c = firrtl.wire : !firrtl.colored<clock, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %g = "firrtl.int.clock_gate"(%c, %en) : (!firrtl.colored<clock, @DV>, !firrtl.uint<1>) -> !firrtl.clock
  }
}

// -----

// The enable gates the clock too.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %clock: !firrtl.clock) {
    %en = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %g = "firrtl.int.clock_gate"(%clock, %en) : (!firrtl.clock, !firrtl.colored<uint<1>, @DV>) -> !firrtl.clock
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %clock: !firrtl.clock) {
    %r = firrtl.wire : !firrtl.colored<asyncreset, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %h = firrtl.int.has_been_reset %clock, %r : !firrtl.colored<asyncreset, @DV>
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %x = firrtl.int.isX %w : !firrtl.colored<uint<8>, @DV>
  }
}

// -----

// A reset cast changes the kind of a reset, not the builds it exists in.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %r = firrtl.wire : !firrtl.colored<asyncreset, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %c = firrtl.resetCast %r : (!firrtl.colored<asyncreset, @DV>) -> !firrtl.reset
  }
}

// -----

// Verbatim text spells its result type too.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %v = firrtl.verbatim.expr "$bits({{0}})"(%w) : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.uint<32>
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %v = firrtl.verbatim.wire "x"(%w) : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.uint<8>
  }
}

// -----

// Operands of sibling colors leave the result no color to carry.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }
  firrtl.module @Test() {
    // expected-note @below {{"t" is declared here}}
    %t = firrtl.wire : !firrtl.colored<uint<4>, @DV::@Trace>
    // expected-note @below {{"p" is declared here}}
    %p = firrtl.wire : !firrtl.colored<uint<4>, @DV::@Perf>
    // expected-error @below {{cannot combine "t" colored @DV::@Trace with "p" colored @DV::@Perf: the layer hierarchy is a tree, so these colors have no join}}
    %v = firrtl.verbatim.expr "{{0}}{{1}}"(%t, %p) : (!firrtl.colored<uint<4>, @DV::@Trace>, !firrtl.colored<uint<4>, @DV::@Perf>) -> !firrtl.colored<uint<8>, @DV::@Trace>
  }
}

// -----

// Every op with a result is checked, not only those that spell it: an LTL
// intrinsic infers its result type without joining its operands' colors.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %d = firrtl.int.ltl.delay %w, 1, 0 : (!firrtl.colored<uint<1>, @DV>) -> !firrtl.uint<1>
  }
}

// -----

// A result whose type cannot carry a color is uncolored.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %w = firrtl.wire : !firrtl.bundle<a: colored<uint<8>, @DV>>
    // expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    %s = firrtl.hwStructCast %w : (!firrtl.bundle<a: colored<uint<8>, @DV>>) -> !hw.struct<a: i8>
  }
}

// -----

// An alias does not hide the color of the leaf it names from a connect.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-note @below {{destination "out" is declared here}}
  firrtl.module @Test(out %out: !firrtl.uint<8>) {
    // expected-note @below {{source "w" is declared here}}
    %w = firrtl.wire : !firrtl.alias<Foo, colored<uint<8>, @DV>>
    // expected-error @below {{connection loses layer color: source "w" is colored @DV but destination "out" is uncolored}}
    firrtl.connect %out, %w : !firrtl.uint<8>, !firrtl.alias<Foo, colored<uint<8>, @DV>>
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-note @below {{destination "agg.a" is declared here}}
  firrtl.module @Test(out %agg: !firrtl.bundle<a: uint<8>>) {
    // expected-note @below {{source "b.a" is declared here}}
    %b = firrtl.wire : !firrtl.alias<Bar, bundle<a: colored<uint<8>, @DV>>>
    // expected-error @below {{connection loses layer color: source "b.a" is colored @DV but destination "agg.a" is uncolored}}
    firrtl.connect %agg, %b : !firrtl.bundle<a: uint<8>>, !firrtl.alias<Bar, bundle<a: colored<uint<8>, @DV>>>
  }
}

// -----

// A layerblock colors what is declared in it with its own layer, no deeper.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }
  firrtl.module @Test() {
    // expected-note @below {{source "t" is declared here}}
    %t = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    firrtl.layerblock @DV {
      // expected-note @below {{destination "w" is declared here}}
      %w = firrtl.wire : !firrtl.uint<8>
      // expected-error @below {{connection loses layer color: source "t" is colored @DV::@Trace but destination "w" is uncolored}}
      firrtl.connect %w, %t : !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV::@Trace>
    }
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }
  firrtl.module @Test() {
    %clk = firrtl.wire : !firrtl.colored<clock, @DV::@Trace>
    firrtl.layerblock @DV {
      // expected-error @below {{is clocked by a value colored @DV::@Trace, but the register is uncolored}}
      %r = firrtl.reg %clk : !firrtl.colored<clock, @DV::@Trace>, !firrtl.uint<8>
    }
  }
}

// -----

// Sibling colors have no join, inside a layerblock as anywhere else.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test() {
    // expected-error @below {{cannot combine "w" colored @Debug with the enclosing layerblock of @DV: the layer hierarchy is a tree, so these colors have no join}}
    firrtl.layerblock @DV {
      // expected-note @below {{"w" is declared here}}
      %w = firrtl.wire : !firrtl.colored<uint<8>, @Debug>
    }
  }
}

// -----

// A layerblock still may not drive a destination that outlives its layer.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test(in %u: !firrtl.uint<8>) {
    // expected-note @below {{destination is defined here}}
    %d = firrtl.wire : !firrtl.colored<uint<8>, @Debug>
    // expected-note @below {{enclosing layer block is defined here}}
    firrtl.layerblock @DV {
      // expected-error @below {{connects to a destination which is defined outside its enclosing layer block}}
      firrtl.connect %d, %u : !firrtl.colored<uint<8>, @Debug>, !firrtl.uint<8>
    }
  }
}

// -----

// The tag of an enum selected by colored data is colored.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-note @below {{destination "o" is declared here}}
  firrtl.module @Test(in %x: !firrtl.uint<8>, out %o: !firrtl.uint<1>) {
    // expected-note @below {{the source reads "sel", which is colored @DV}}
    %sel = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %ea = firrtl.enumcreate a(%x) : (!firrtl.uint<8>) -> !firrtl.enum<a: uint<8>, b: uint<8>>
    %eb = firrtl.enumcreate b(%x) : (!firrtl.uint<8>) -> !firrtl.enum<a: uint<8>, b: uint<8>>
    %m = firrtl.mux(%sel, %ea, %eb) : (!firrtl.colored<uint<1>, @DV>, !firrtl.enum<a: uint<8>, b: uint<8>>, !firrtl.enum<a: uint<8>, b: uint<8>>) -> !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    %t = firrtl.istag %m a : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    // expected-error @below {{connection loses layer color: the source is colored @DV but destination "o" is uncolored}}
    firrtl.connect %o, %t : !firrtl.uint<1>, !firrtl.colored<uint<1>, @DV>
  }
}

// -----

// Connects are checked through enum variants.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    // expected-note @below {{source "m.a" is declared here}}
    %m = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    // expected-note @below {{destination "e.a" is declared here}}
    %e = firrtl.wire : !firrtl.enum<a: uint<8>, b: uint<8>>
    // expected-error @below {{connection loses layer color: source "m.a" is colored @DV but destination "e.a" is uncolored}}
    firrtl.connect %e, %m : !firrtl.enum<a: uint<8>, b: uint<8>>, !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
  }
}

// -----

// A match on a colored enum is a colored condition.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-note @below {{destination "o" is declared here}}
  firrtl.module @Test(out %o: !firrtl.uint<1>) {
    %e = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    // expected-note @below {{the 'match' is here}}
    firrtl.match %e : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>> {
      case a(%v) {
        %c = firrtl.constant 1 : !firrtl.uint<1>
        // expected-error @below {{connection loses layer color: the connect is under the 'match' subject "e" colored @DV but destination "o" is uncolored}}
        firrtl.connect %o, %c : !firrtl.uint<1>, !firrtl.uint<1>
      }
      case b(%w) {
      }
    }
  }
}

// -----

// Which element a subaccess writes depends on its index, so a colored index
// may not select among less colored elements.  The subaccess's own type joins
// the index's color in and is no guide to what is being written.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %x: !firrtl.uint<8>, out %o: !firrtl.vector<uint<8>, 4>) {
    %i = firrtl.wire : !firrtl.colored<uint<2>, @DV>
    %e = firrtl.subaccess %o[%i] : !firrtl.vector<uint<8>, 4>, !firrtl.colored<uint<2>, @DV>
    // expected-error @below {{destination is selected by an index colored @DV, but the vector's elements are uncolored}}
    firrtl.connect %e, %x : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }
}

// -----

// A subaccess placed in a layerblock does not make the vector it indexes part
// of the layerblock.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %x: !firrtl.uint<8>, out %o: !firrtl.vector<uint<8>, 4>) {
    %i = firrtl.wire : !firrtl.colored<uint<2>, @DV>
    firrtl.layerblock @DV {
      %e = firrtl.subaccess %o[%i] : !firrtl.vector<uint<8>, 4>, !firrtl.colored<uint<2>, @DV>
      // expected-error @below {{destination is selected by an index colored @DV, but the vector's elements are uncolored}}
      firrtl.connect %e, %x : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
  }
}

// -----

// The variants of an enum share their storage, so reading one variant of a
// value built from another reads the same bits.  An enum is colored as a
// whole or not at all.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(out %o: !firrtl.uint<8>) {
    %v = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{the result of this 'firrtl.enumcreate' op has an enum whose variants differ in layer color}}
    %e = firrtl.enumcreate a(%v) : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.enum<a: colored<uint<8>, @DV>, b: uint<8>>
    %p = firrtl.subtag %e[b] : !firrtl.enum<a: colored<uint<8>, @DV>, b: uint<8>>
    firrtl.connect %o, %p : !firrtl.uint<8>, !firrtl.uint<8>
  }
}

// -----

// A mux colors an enum from either operand.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test(in %s: !firrtl.uint<1>, in %eu: !firrtl.enum<a: uint<8>>) {
    %ec = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @DV>>
    // expected-error @below {{'firrtl.mux' op inferred type(s) '!firrtl.enum<a: colored<uint<8>, @DV>>' are incompatible with return type(s) of operation '!firrtl.enum<a: uint<8>>'}}
    // expected-error @below {{failed to infer returned types}}
    %m = firrtl.mux(%s, %eu, %ec) : (!firrtl.uint<1>, !firrtl.enum<a: uint<8>>, !firrtl.enum<a: colored<uint<8>, @DV>>) -> !firrtl.enum<a: uint<8>>
  }
}

// -----

// An enum with a tag and no leaf has nowhere to carry a color, so colored
// data may not select it.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %sel = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %u = firrtl.wire : !firrtl.bundle<>
    %ea = firrtl.enumcreate a(%u) : (!firrtl.bundle<>) -> !firrtl.enum<a: bundle<>, b: bundle<>>
    %eb = firrtl.enumcreate b(%u) : (!firrtl.bundle<>) -> !firrtl.enum<a: bundle<>, b: bundle<>>
    // expected-error @below {{result would be colored @DV, but it has an enum with no leaf to carry a layer color}}
    // expected-error @below {{failed to infer returned types}}
    %m = firrtl.mux(%sel, %ea, %eb) : (!firrtl.colored<uint<1>, @DV>, !firrtl.enum<a: bundle<>, b: bundle<>>, !firrtl.enum<a: bundle<>, b: bundle<>>) -> !firrtl.enum<a: bundle<>, b: bundle<>>
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %sel = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %u = firrtl.wire : !firrtl.bundle<>
    %eb = firrtl.enumcreate b(%u) : (!firrtl.bundle<>) -> !firrtl.enum<a: bundle<>, b: bundle<>>
    // expected-note @below {{destination "w" is declared here}}
    %w = firrtl.wire : !firrtl.enum<a: bundle<>, b: bundle<>>
    // expected-note @below {{the 'when' is here}}
    firrtl.when %sel : !firrtl.colored<uint<1>, @DV> {
      // expected-error @below {{connection loses layer color: the connect is under the 'when' condition "sel" colored @DV but destination "w" is uncolored}}
      firrtl.connect %w, %eb : !firrtl.enum<a: bundle<>, b: bundle<>>, !firrtl.enum<a: bundle<>, b: bundle<>>
    }
  }
}

// -----

// A statement happens where everything it reads exists, so what it reads may
// not have sibling colors.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>) {
    // expected-note @below {{"a" is declared here}}
    %a = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-note @below {{"b" is declared here}}
    %b = firrtl.wire : !firrtl.colored<uint<8>, @Debug>
    // expected-error @below {{cannot combine "a" colored @DV with "b" colored @Debug: the layer hierarchy is a tree, so these colors have no join}}
    firrtl.printf %clock, %en, "%x %x"(%a, %b) : !firrtl.clock, !firrtl.uint<1>, !firrtl.colored<uint<8>, @DV>, !firrtl.colored<uint<8>, @Debug>
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>) {
    // expected-note @below {{"a" is declared here}}
    %a = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-note @below {{the layerblock of @Debug is here}}
    firrtl.layerblock @Debug {
      // expected-error @below {{cannot combine "a" colored @DV with the enclosing layerblock of @Debug: the layer hierarchy is a tree, so these colors have no join}}
      firrtl.printf %clock, %en, "%x"(%a) : !firrtl.clock, !firrtl.uint<1>, !firrtl.colored<uint<8>, @DV>
    }
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>) {
    %a = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %b = firrtl.wire : !firrtl.colored<uint<1>, @Debug>
    // expected-note @below {{the 'when' is here}}
    firrtl.when %a : !firrtl.colored<uint<1>, @DV> {
      // expected-note @below {{the 'when' is here}}
      firrtl.when %b : !firrtl.colored<uint<1>, @Debug> {
        // expected-error @below {{cannot combine the 'when' condition "b" colored @Debug with the 'when' condition "a" colored @DV: the layer hierarchy is a tree, so these colors have no join}}
        firrtl.printf %clock, %en, "hi" : !firrtl.clock, !firrtl.uint<1>
      }
    }
  }
}

// -----

// A condition between a connect and the declaration it drives colors the
// connect, even when the source was declared under that condition.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  // expected-note @below {{destination "out" is declared here}}
  firrtl.module @Test(in %x: !firrtl.uint<8>, out %out: !firrtl.uint<8>) {
    %c = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // expected-note @below {{the 'when' is here}}
    firrtl.when %c : !firrtl.colored<uint<1>, @DV> {
      %t = firrtl.wire : !firrtl.uint<8>
      firrtl.connect %t, %x : !firrtl.uint<8>, !firrtl.uint<8>
      // expected-error @below {{connection loses layer color: the connect is under the 'when' condition "c" colored @DV but destination "out" is uncolored}}
      firrtl.connect %out, %t : !firrtl.uint<8>, !firrtl.uint<8>
    }
  }
}

// -----

// An enum with a tag and no leaf is an uncolored leaf wherever it is nested.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    // expected-error @below {{has an enum whose variants differ in layer color}}
    %e = firrtl.wire : !firrtl.enum<a: enum<x: bundle<>, y: bundle<>>, b: colored<uint<8>, @DV>>
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    %ck = firrtl.wire : !firrtl.colored<clock, @DV>
    // expected-error @below {{is clocked by a value colored @DV, but}}
    %r = firrtl.reg %ck : !firrtl.colored<clock, @DV>, !firrtl.bundle<t: enum<x: bundle<>, y: bundle<>>, v: colored<uint<8>, @DV>>
  }
}

// -----

// Matching leaves of a mux's operands may not have sibling colors.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }
  firrtl.module @Test(in %s: !firrtl.uint<1>,
                      // expected-note @below {{"a.x" is declared here}}
                      in %a: !firrtl.bundle<x: colored<uint<1>, @DV::@Trace>, y: uint<1>>,
                      // expected-note @below {{"b.x" is declared here}}
                      in %b: !firrtl.bundle<x: colored<uint<1>, @DV::@Perf>, y: uint<1>>) {
    // expected-error @below {{cannot combine "a.x" colored @DV::@Trace with "b.x" colored @DV::@Perf: the layer hierarchy is a tree, so these colors have no join}}
    // expected-error @below {{failed to infer returned types}}
    %m = firrtl.mux(%s, %a, %b) : (!firrtl.uint<1>, !firrtl.bundle<x: colored<uint<1>, @DV::@Trace>, y: uint<1>>, !firrtl.bundle<x: colored<uint<1>, @DV::@Perf>, y: uint<1>>) -> !firrtl.bundle<x: colored<uint<1>, @DV::@Trace>, y: uint<1>>
  }
}

// -----

// An operand that reaches every leaf of the result reaches it from all of its
// own leaves, which therefore need a join.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }
  // expected-note @below {{"a.x" is declared here}}
  firrtl.module @Test(in %a: !firrtl.bundle<x: colored<uint<1>, @DV::@Trace>, y: colored<uint<1>, @DV::@Perf>>) {
    // expected-error @below {{cannot combine "a.x" colored @DV::@Trace with "a.y" colored @DV::@Perf: the layer hierarchy is a tree, so these colors have no join}}
    // expected-error @below {{failed to infer returned types}}
    %s = firrtl.int.sizeof %a : (!firrtl.bundle<x: colored<uint<1>, @DV::@Trace>, y: colored<uint<1>, @DV::@Perf>>) -> !firrtl.uint<32>
  }
}

// -----

// The conditions and layerblocks around a connect need a join too, and the
// diagnostic names the two that have none.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test(in %x: !firrtl.uint<8>) {
    %c = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // expected-note @below {{the layerblock of @Debug is here}}
    firrtl.layerblock @Debug {
      %w = firrtl.wire : !firrtl.uint<8>
      // expected-note @below {{the 'when' is here}}
      firrtl.when %c : !firrtl.colored<uint<1>, @DV> {
        // expected-error @below {{cannot combine the 'when' condition "c" colored @DV with the enclosing layerblock of @Debug: the layer hierarchy is a tree, so these colors have no join}}
        firrtl.connect %w, %x : !firrtl.uint<8>, !firrtl.uint<8>
      }
    }
  }
}

// -----

// What a connect drives is the join of its source and the conditions between
// it and the destination.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test() {
    %c = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // expected-note @below {{source "s" is declared here}}
    %s = firrtl.wire : !firrtl.colored<uint<8>, @Debug>
    %w = firrtl.wire : !firrtl.colored<uint<8>, @Debug>
    // expected-note @below {{the 'when' is here}}
    firrtl.when %c : !firrtl.colored<uint<1>, @DV> {
      // expected-error @below {{cannot combine source "s" colored @Debug with the 'when' condition "c" colored @DV: the layer hierarchy is a tree, so these colors have no join}}
      firrtl.connect %w, %s : !firrtl.colored<uint<8>, @Debug>, !firrtl.colored<uint<8>, @Debug>
    }
  }
}

// -----

// The elements of a vector share one type, and a diagnostic names the first.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.module @Test() {
    // expected-note @below {{source "a[0].x" is declared here}}
    %a = firrtl.wire : !firrtl.vector<bundle<x: colored<uint<1>, @DV>>, 2>
    // expected-note @below {{destination "b[0].x" is declared here}}
    %b = firrtl.wire : !firrtl.vector<bundle<x: uint<1>>, 2>
    // expected-error @below {{connection loses layer color: source "a[0].x" is colored @DV but destination "b[0].x" is uncolored}}
    firrtl.connect %b, %a : !firrtl.vector<bundle<x: uint<1>>, 2>, !firrtl.vector<bundle<x: colored<uint<1>, @DV>>, 2>
  }
}

// -----

// A colored index reaches the element it selects, which has a color of its
// own.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Test() {
    %v = firrtl.wire : !firrtl.vector<colored<uint<8>, @A>, 4>
    // expected-note @below {{"i" is declared here}}
    %i = firrtl.wire : !firrtl.colored<uint<2>, @B>
    // expected-error @below {{cannot combine "i" colored @B with an element of "v" colored @A: the layer hierarchy is a tree, so these colors have no join}}
    %e = firrtl.subaccess %v[%i] : !firrtl.vector<colored<uint<8>, @A>, 4>, !firrtl.colored<uint<2>, @B>
  }
}

// -----

// Hardware with no name of its own is pointed at by a note.
firrtl.circuit "Test" {
  firrtl.layer @DV bind {}
  firrtl.layer @Debug bind {}
  firrtl.module @Test() {
    %c = firrtl.wire : !firrtl.colored<uint<1>, @Debug>
    // expected-error @below {{cannot combine hardware colored @Debug with the enclosing layerblock of @DV: the layer hierarchy is a tree, so these colors have no join}}
    firrtl.layerblock @DV {
      // expected-note @below {{hardware is defined here}}
      %n = firrtl.not %c : (!firrtl.colored<uint<1>, @Debug>) -> !firrtl.colored<uint<1>, @Debug>
    }
  }
}

// -----

// A cast collapses its operand to one leaf, so the operand's leaves need a
// join.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Test() {
    %e = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>
    // expected-error @below {{cannot combine field 'a' of the operand colored @A with field 'b' of the operand colored @B: the layer hierarchy is a tree, so these colors have no join}}
    // expected-error @below {{failed to infer returned types}}
    %u = firrtl.asUInt %e : (!firrtl.enum<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>) -> !firrtl.uint<8>
  }
}

// -----

// The tag of an enum exists wherever any variant does.
firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Test() {
    // expected-note @below {{"e.a" is declared here}}
    %e = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>
    // expected-error @below {{cannot combine "e.a" colored @A with "e.b" colored @B: the layer hierarchy is a tree, so these colors have no join}}
    %t = firrtl.istag %e a : !firrtl.enum<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>
  }
}

// -----

firrtl.circuit "Test" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Test() {
    %e = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>
    // expected-error @below {{cannot combine field 'a' of the input colored @A with field 'b' of the input colored @B: the layer hierarchy is a tree, so these colors have no join}}
    %t = firrtl.tagextract %e : !firrtl.enum<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>
  }
}
