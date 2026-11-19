// RUN: circt-opt %s | circt-opt | FileCheck %s

firrtl.circuit "Test" {
  firrtl.layer @Debug bind {}
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
    firrtl.layer @Perf bind {}
  }

  firrtl.module @Test() {}

  // A color is written on a leaf type.  An aggregate has no color of its own:
  // coloring one colors its leaves, so there is no node color to keep in sync.
  // CHECK-LABEL: firrtl.module @RoundTrip
  firrtl.module @RoundTrip() {
    // CHECK: !firrtl.colored<uint<8>, @Debug>
    %a = firrtl.wire : !firrtl.colored<uint<8>, @Debug>
    // CHECK: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    %b = firrtl.wire : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    // CHECK: !firrtl.vector<colored<uint<8>, @DV::@Trace>, 4>
    %c = firrtl.wire : !firrtl.vector<colored<uint<8>, @DV::@Trace>, 4>
    // CHECK: !firrtl.bundle<v flip: colored<uint<8>, @DV>>
    %d = firrtl.wire : !firrtl.bundle<v flip: colored<uint<8>, @DV>>
    // 'const' and a color are orthogonal, and the color is the outer spelling.
    // CHECK: !firrtl.colored<const.uint<8>, @DV>
    %e = firrtl.wire : !firrtl.colored<const.uint<8>, @DV>
    // CHECK: !firrtl.colored<clock, @DV>
    %f = firrtl.wire : !firrtl.colored<clock, @DV>
    // CHECK: !firrtl.enum<a: colored<uint<8>, @DV>>
    %g = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @DV>>
    // A zero-width payload is a leaf and keeps its color; only an uncolored
    // one is elided.
    // CHECK: !firrtl.enum<a: colored<uint<0>, @DV>, b: colored<uint<0>, @DV>>
    %h = firrtl.wire : !firrtl.enum<a: colored<uint<0>, @DV>, b: colored<uint<0>, @DV>>
    // An empty vector has no leaf, so it is uncolored.
    // CHECK: !firrtl.vector<uint<8>, 0>
    %i = firrtl.wire : !firrtl.vector<colored<uint<8>, @DV>, 0>
  }

  // Coloring an aggregate is accepted on input and sinks into the leaves; the
  // printed form only ever carries leaf colors.
  // CHECK-LABEL: firrtl.module @SinksIntoLeaves
  firrtl.module @SinksIntoLeaves() {
    // CHECK: !firrtl.bundle<a: colored<uint<8>, @DV>, b: colored<uint<4>, @DV>>
    %a = firrtl.wire : !firrtl.colored<bundle<a: uint<8>, b: uint<4>>, @DV>
    // CHECK: !firrtl.vector<colored<uint<8>, @DV>, 4>
    %b = firrtl.wire : !firrtl.colored<vector<uint<8>, 4>, @DV>
    // A leaf keeps the deeper of the two colors.
    // CHECK: !firrtl.bundle<a: colored<uint<8>, @DV>, b: colored<uint<4>, @DV::@Trace>>
    %c = firrtl.wire : !firrtl.colored<bundle<a: uint<8>, b: colored<uint<4>, @DV::@Trace>>, @DV>
    // An aggregate with no leaves has nothing to color.
    // CHECK: !firrtl.bundle<>
    %d = firrtl.wire : !firrtl.colored<bundle<>, @DV>
  }

  // Colored ports are part of the module signature.
  // CHECK-LABEL: firrtl.module @Ports
  // CHECK-SAME: in %in: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  firrtl.module @Ports(
      in %in: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>,
      out %out: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>) {
    firrtl.connect %out, %in : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>, !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  }

  // Gain-only: an uncolored source may drive a colored destination, and an
  // ancestor color may drive a descendant color.
  // CHECK-LABEL: firrtl.module @Gain
  firrtl.module @Gain(in %src: !firrtl.uint<8>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %w, %src : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    %t = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    firrtl.connect %t, %w : !firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.colored<uint<8>, @DV>
  }

  // A colored field behind a flip flows the other way, so the gain-only check
  // swaps sides on it: here the uncolored half drives the colored half.
  // CHECK-LABEL: firrtl.module @FlippedField
  firrtl.module @FlippedField() {
    %a = firrtl.wire : !firrtl.bundle<v flip: colored<uint<8>, @DV>>
    %b = firrtl.wire : !firrtl.bundle<v flip: uint<8>>
    firrtl.connect %b, %a : !firrtl.bundle<v flip: uint<8>>, !firrtl.bundle<v flip: colored<uint<8>, @DV>>
  }

  // An expression carries the join of its operands' colors.
  // CHECK-LABEL: firrtl.module @Join
  firrtl.module @Join(in %a: !firrtl.uint<8>, in %b: !firrtl.colored<uint<8>, @DV>) {
    // CHECK: firrtl.add %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<9>, @DV>
    %add = firrtl.add %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<9>, @DV>
    // CHECK: firrtl.sub {{.*}} -> !firrtl.colored<uint<9>, @DV>
    %sub = firrtl.sub %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<9>, @DV>
    // CHECK: firrtl.and {{.*}} -> !firrtl.colored<uint<8>, @DV>
    %and = firrtl.and %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.or {{.*}} -> !firrtl.colored<uint<8>, @DV>
    %or = firrtl.or %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.xor {{.*}} -> !firrtl.colored<uint<8>, @DV>
    %xor = firrtl.xor %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.not %b : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    %not = firrtl.not %b : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.bits %b 3 to 0 : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<4>, @DV>
    %bits = firrtl.bits %b 3 to 0 : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<4>, @DV>
    // CHECK: firrtl.cat {{.*}} -> !firrtl.colored<uint<16>, @DV>
    %cat = firrtl.cat %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<16>, @DV>
    // CHECK: firrtl.eq {{.*}} -> !firrtl.colored<uint<1>, @DV>
    %eq = firrtl.eq %a, %b : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<1>, @DV>
    // A colored condition colors the whole mux.
    // CHECK: firrtl.mux({{.*}}) : (!firrtl.colored<uint<1>, @DV>, !firrtl.uint<8>, !firrtl.uint<8>) -> !firrtl.colored<uint<8>, @DV>
    %mux = firrtl.mux(%eq, %a, %a) : (!firrtl.colored<uint<1>, @DV>, !firrtl.uint<8>, !firrtl.uint<8>) -> !firrtl.colored<uint<8>, @DV>
  }

  // A subfield or subindex result is the element type, which already carries
  // the element's color; nothing has to be recovered by walking back to the
  // declaration.
  // CHECK-LABEL: firrtl.module @Subaccess
  firrtl.module @Subaccess(in %i: !firrtl.uint<2>, in %ci: !firrtl.colored<uint<2>, @DV>) {
    %s = firrtl.wire : !firrtl.bundle<x: uint<7>, y: colored<uint<8>, @DV>>
    // CHECK: %[[Y:.+]] = firrtl.subfield %s[y] : !firrtl.bundle<x: uint<7>, y: colored<uint<8>, @DV>>
    %y = firrtl.subfield %s[y] : !firrtl.bundle<x: uint<7>, y: colored<uint<8>, @DV>>
    // CHECK: %[[X:.+]] = firrtl.subfield %s[x] : !firrtl.bundle<x: uint<7>, y: colored<uint<8>, @DV>>
    %x = firrtl.subfield %s[x] : !firrtl.bundle<x: uint<7>, y: colored<uint<8>, @DV>>
    %v = firrtl.wire : !firrtl.vector<colored<uint<8>, @Debug>, 4>
    // CHECK: firrtl.subindex %v[1] : !firrtl.vector<colored<uint<8>, @Debug>, 4>
    %v1 = firrtl.subindex %v[1] : !firrtl.vector<colored<uint<8>, @Debug>, 4>
    // A dynamic index the read depends on colors the read.
    %u = firrtl.wire : !firrtl.vector<uint<8>, 4>
    // CHECK: firrtl.subaccess %u[%ci] : !firrtl.vector<uint<8>, 4>, !firrtl.colored<uint<2>, @DV>
    %ua = firrtl.subaccess %u[%ci] : !firrtl.vector<uint<8>, 4>, !firrtl.colored<uint<2>, @DV>
  }

  // A selected element keeps exactly its own colors.
  // No field of it is matched against a field of the bundle it came from, even
  // where the two have as many fields, or fields of the same names.
  // CHECK-LABEL: firrtl.module @SelectionShapes
  firrtl.module @SelectionShapes(
      in %i: !firrtl.bundle<inst: bundle<op: uint<5>, pc: uint<7>>, gid: colored<uint<32>, @DV>>,
      in %r: !firrtl.bundle<a: bundle<b: uint<1>, a: uint<1>>, b: colored<uint<1>, @DV>>,
      in %w: !firrtl.bundle<s: vector<bundle<p: uint<1>, q: colored<uint<1>, @DV>>, 2>, x: bundle<s: vector<bundle<p: uint<1>, q: uint<1>>, 2>, t: uint<1>>>,
      out %o0: !firrtl.uint<7>, out %o1: !firrtl.uint<1>, out %o2: !firrtl.uint<1>) {
    // CHECK: %[[INST:.+]] = firrtl.subfield %i[inst]
    // CHECK: %[[PC:.+]] = firrtl.subfield %[[INST]][pc] : !firrtl.bundle<op: uint<5>, pc: uint<7>>
    // CHECK: firrtl.connect %o0, %[[PC]] : !firrtl.uint<7>{{$}}
    %inst = firrtl.subfield %i[inst] : !firrtl.bundle<inst: bundle<op: uint<5>, pc: uint<7>>, gid: colored<uint<32>, @DV>>
    %pc = firrtl.subfield %inst[pc] : !firrtl.bundle<op: uint<5>, pc: uint<7>>
    firrtl.connect %o0, %pc : !firrtl.uint<7>, !firrtl.uint<7>
    // CHECK: %[[RA:.+]] = firrtl.subfield %r[a]
    // CHECK: %[[RAA:.+]] = firrtl.subfield %[[RA]][a] : !firrtl.bundle<b: uint<1>, a: uint<1>>
    // CHECK: firrtl.connect %o1, %[[RAA]] : !firrtl.uint<1>{{$}}
    %ra = firrtl.subfield %r[a] : !firrtl.bundle<a: bundle<b: uint<1>, a: uint<1>>, b: colored<uint<1>, @DV>>
    %raa = firrtl.subfield %ra[a] : !firrtl.bundle<b: uint<1>, a: uint<1>>
    firrtl.connect %o1, %raa : !firrtl.uint<1>, !firrtl.uint<1>
    // CHECK: %[[WX:.+]] = firrtl.subfield %w[x]
    // CHECK: %[[WXS:.+]] = firrtl.subfield %[[WX]][s] : !firrtl.bundle<s: vector<bundle<p: uint<1>, q: uint<1>>, 2>, t: uint<1>>
    // CHECK: %[[WXS0:.+]] = firrtl.subindex %[[WXS]][0] : !firrtl.vector<bundle<p: uint<1>, q: uint<1>>, 2>
    // CHECK: %[[Q:.+]] = firrtl.subfield %[[WXS0]][q] : !firrtl.bundle<p: uint<1>, q: uint<1>>
    // CHECK: firrtl.connect %o2, %[[Q]] : !firrtl.uint<1>{{$}}
    %wx = firrtl.subfield %w[x] : !firrtl.bundle<s: vector<bundle<p: uint<1>, q: colored<uint<1>, @DV>>, 2>, x: bundle<s: vector<bundle<p: uint<1>, q: uint<1>>, 2>, t: uint<1>>>
    %wxs = firrtl.subfield %wx[s] : !firrtl.bundle<s: vector<bundle<p: uint<1>, q: uint<1>>, 2>, t: uint<1>>
    %wxs0 = firrtl.subindex %wxs[0] : !firrtl.vector<bundle<p: uint<1>, q: uint<1>>, 2>
    %q = firrtl.subfield %wxs0[q] : !firrtl.bundle<p: uint<1>, q: uint<1>>
    firrtl.connect %o2, %q : !firrtl.uint<1>, !firrtl.uint<1>
  }

  // An operand that has the result's shape reaches it leaf for leaf, matched
  // by field name.
  // An operand of any other shape reaches every leaf of the result.
  // CHECK-LABEL: firrtl.module @LeafwiseAndWhole
  firrtl.module @LeafwiseAndWhole(
      in %sel: !firrtl.uint<1>,
      in %csel: !firrtl.colored<uint<1>, @DV>,
      in %a: !firrtl.bundle<x: colored<uint<1>, @DV>, y: uint<1>>,
      in %b: !firrtl.bundle<x: uint<1>, y: colored<uint<1>, @DV::@Trace>>,
      in %u: !firrtl.vector<uint<4>, 2>,
      in %v: !firrtl.vector<colored<uint<4>, @DV>, 2>,
      in %c: !firrtl.bundle<x: uint<1>, y: colored<uint<1>, @DV>>) {
    // CHECK: firrtl.mux(%sel, %a, %b) : {{.*}} -> !firrtl.bundle<x: colored<uint<1>, @DV>, y: colored<uint<1>, @DV::@Trace>>
    %m = firrtl.mux(%sel, %a, %b) : (!firrtl.uint<1>, !firrtl.bundle<x: colored<uint<1>, @DV>, y: uint<1>>, !firrtl.bundle<x: uint<1>, y: colored<uint<1>, @DV::@Trace>>) -> !firrtl.bundle<x: colored<uint<1>, @DV>, y: colored<uint<1>, @DV::@Trace>>
    // CHECK: firrtl.mux(%csel, %a, %b) : {{.*}} -> !firrtl.bundle<x: colored<uint<1>, @DV>, y: colored<uint<1>, @DV::@Trace>>
    %cm = firrtl.mux(%csel, %a, %b) : (!firrtl.colored<uint<1>, @DV>, !firrtl.bundle<x: colored<uint<1>, @DV>, y: uint<1>>, !firrtl.bundle<x: uint<1>, y: colored<uint<1>, @DV::@Trace>>) -> !firrtl.bundle<x: colored<uint<1>, @DV>, y: colored<uint<1>, @DV::@Trace>>
    // CHECK: firrtl.multibit_mux %sel, %a, %a : !firrtl.uint<1>, !firrtl.bundle<x: colored<uint<1>, @DV>, y: uint<1>>
    %mm = firrtl.multibit_mux %sel, %a, %a : !firrtl.uint<1>, !firrtl.bundle<x: colored<uint<1>, @DV>, y: uint<1>>
    // CHECK: firrtl.elementwise_and %u, %v : {{.*}} -> !firrtl.vector<colored<uint<4>, @DV>, 2>
    %and = firrtl.elementwise_and %u, %v : (!firrtl.vector<uint<4>, 2>, !firrtl.vector<colored<uint<4>, @DV>, 2>) -> !firrtl.vector<colored<uint<4>, @DV>, 2>
    // CHECK: firrtl.int.sizeof %c : (!firrtl.bundle<x: uint<1>, y: colored<uint<1>, @DV>>) -> !firrtl.colored<uint<32>, @DV>
    %size = firrtl.int.sizeof %c : (!firrtl.bundle<x: uint<1>, y: colored<uint<1>, @DV>>) -> !firrtl.colored<uint<32>, @DV>
  }

  // A register may be more colored than its clock, reset and reset value, never
  // less: each of them may gain color into the register.
  // CHECK-LABEL: firrtl.module @Registers
  firrtl.module @Registers(in %clk: !firrtl.clock, in %rst: !firrtl.uint<1>, in %d: !firrtl.uint<8>) {
    %dvClk = firrtl.wire : !firrtl.colored<clock, @DV>
    %dvRst = firrtl.wire : !firrtl.colored<asyncreset, @DV>
    %dvVal = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.reg %clk : !firrtl.clock, !firrtl.colored<uint<8>, @DV>
    %a = firrtl.reg %clk : !firrtl.clock, !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.reg %dvClk : !firrtl.colored<clock, @DV>, !firrtl.colored<uint<8>, @DV>
    %b = firrtl.reg %dvClk : !firrtl.colored<clock, @DV>, !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.reg %dvClk : !firrtl.colored<clock, @DV>, !firrtl.colored<uint<8>, @DV::@Trace>
    %c = firrtl.reg %dvClk : !firrtl.colored<clock, @DV>, !firrtl.colored<uint<8>, @DV::@Trace>
    // CHECK: firrtl.regreset %dvClk, %dvRst, %d
    %e = firrtl.regreset %dvClk, %dvRst, %d : !firrtl.colored<clock, @DV>, !firrtl.colored<asyncreset, @DV>, !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.regreset %clk, %rst, %dvVal
    %f = firrtl.regreset %clk, %rst, %dvVal : !firrtl.clock, !firrtl.uint<1>, !firrtl.colored<uint<8>, @DV>, !firrtl.colored<uint<8>, @DV::@Trace>
    // A partially colored register takes a reset value colored the same way,
    // or less.
    %mixed = firrtl.wire : !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
    // CHECK: firrtl.regreset %clk, %rst, %mixed
    %g = firrtl.regreset %clk, %rst, %mixed : !firrtl.clock, !firrtl.uint<1>, !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>, !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
    %plain = firrtl.wire : !firrtl.bundle<a: uint<8>, b: uint<8>>
    // CHECK: firrtl.regreset %clk, %rst, %plain
    %h = firrtl.regreset %clk, %rst, %plain : !firrtl.clock, !firrtl.uint<1>, !firrtl.bundle<a: uint<8>, b: uint<8>>, !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
  }

  // An op that spells its own result type may spell more color than its
  // operands carry, never less.
  // CHECK-LABEL: firrtl.module @SpelledResults
  firrtl.module @SpelledResults(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %u: !firrtl.uint<8>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %b = firrtl.wire : !firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>
    // CHECK: firrtl.bitcast %w : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    %0 = firrtl.bitcast %w : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.bitcast %b : (!firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>) -> !firrtl.colored<uint<8>, @DV::@Trace>
    %1 = firrtl.bitcast %b : (!firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>) -> !firrtl.colored<uint<8>, @DV::@Trace>
    // CHECK: firrtl.bitcast %u : (!firrtl.uint<8>) -> !firrtl.colored<uint<8>, @DV>
    %2 = firrtl.bitcast %u : (!firrtl.uint<8>) -> !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.int.generic "circt_sizeof" %w : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<32>, @DV>
    %3 = firrtl.int.generic "circt_sizeof" %w : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<32>, @DV>
    // An uncolored clock gate is untouched.
    // CHECK: firrtl.int.clock_gate %clock, %en
    %4 = firrtl.int.clock_gate %clock, %en
  }

  // An alias declared around a colored leaf keeps its name.  Coloring an
  // alias changes the type it names, so the name is dropped, as with const.
  // CHECK-LABEL: firrtl.module @Aliases
  firrtl.module @Aliases(in %u: !firrtl.uint<8>) {
    // CHECK: %a = firrtl.wire : !firrtl.alias<Foo, colored<uint<8>, @DV>>
    %a = firrtl.wire : !firrtl.alias<Foo, colored<uint<8>, @DV>>
    // CHECK: %b = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %b = firrtl.wire : !firrtl.colored<alias<Foo, uint<8>>, @DV>
    // CHECK: firrtl.connect %a, %u
    firrtl.connect %a, %u : !firrtl.alias<Foo, colored<uint<8>, @DV>>, !firrtl.uint<8>
    // CHECK: firrtl.connect %b, %a
    firrtl.connect %b, %a : !firrtl.colored<uint<8>, @DV>, !firrtl.alias<Foo, colored<uint<8>, @DV>>
  }

  // An enum's tag has no color of its own.  Reading it collapses the enum to
  // one leaf, colored with the join of the variants' colors.
  // CHECK-LABEL: firrtl.module @Enums
  firrtl.module @Enums(in %x: !firrtl.uint<8>) {
    %sel = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %ea = firrtl.enumcreate a(%x) : (!firrtl.uint<8>) -> !firrtl.enum<a: uint<8>, b: uint<8>>
    %eb = firrtl.enumcreate b(%x) : (!firrtl.uint<8>) -> !firrtl.enum<a: uint<8>, b: uint<8>>
    %m = firrtl.mux(%sel, %ea, %eb) : (!firrtl.colored<uint<1>, @DV>, !firrtl.enum<a: uint<8>, b: uint<8>>, !firrtl.enum<a: uint<8>, b: uint<8>>) -> !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    %t = firrtl.istag %m a : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    %o = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // CHECK: firrtl.connect %o, %{{.+}} : !firrtl.colored<uint<1>, @DV>
    firrtl.connect %o, %t : !firrtl.colored<uint<1>, @DV>
    %x0 = firrtl.tagextract %m : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    %o1 = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    // CHECK: firrtl.connect %o1, %{{.+}} : !firrtl.colored<uint<1>, @DV>
    firrtl.connect %o1, %x0 : !firrtl.colored<uint<1>, @DV>
    %e = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    // CHECK: firrtl.connect %e, %{{.+}} : !firrtl.enum
    firrtl.connect %e, %m : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    // A match on a colored enum colors what its arms drive.
    firrtl.match %e : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>> {
      case a(%v) {
        // CHECK: firrtl.connect %o, %c1_ui1
        %c = firrtl.constant 1 : !firrtl.uint<1>
        firrtl.connect %o, %c : !firrtl.colored<uint<1>, @DV>, !firrtl.uint<1>
      }
      case b(%w) {
      }
    }
  }

  // A condition colors a connect only when it lies between the connect and
  // the declaration it drives.  A wire declared under a colored `when` and
  // driven there does not depend on the condition.
  // CHECK-LABEL: firrtl.module @WhenLocal
  firrtl.module @WhenLocal(in %x: !firrtl.uint<8>) {
    %c = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %sink = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.when %c : !firrtl.colored<uint<1>, @DV> {
      %t = firrtl.wire : !firrtl.uint<8>
      // CHECK: firrtl.connect %t, %x
      firrtl.connect %t, %x : !firrtl.uint<8>, !firrtl.uint<8>
      // CHECK: firrtl.connect %sink, %t
      firrtl.connect %sink, %t : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
  }

  // A colored index may select which element is written when what is written
  // in it is at least as colored, whatever the element's other fields are.
  // CHECK-LABEL: firrtl.module @SubaccessField
  firrtl.module @SubaccessField(in %x: !firrtl.uint<8>) {
    %i = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %v = firrtl.wire : !firrtl.vector<bundle<p: uint<8>, q: colored<uint<8>, @DV>>, 2>
    %e = firrtl.subaccess %v[%i] : !firrtl.vector<bundle<p: uint<8>, q: colored<uint<8>, @DV>>, 2>, !firrtl.colored<uint<1>, @DV>
    %q = firrtl.subfield %e[q] : !firrtl.bundle<p: colored<uint<8>, @DV>, q: colored<uint<8>, @DV>>
    // CHECK: firrtl.connect %{{.+}}, %x : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.connect %q, %x : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }
}
