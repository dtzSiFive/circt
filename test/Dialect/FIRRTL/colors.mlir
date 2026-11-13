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
}
