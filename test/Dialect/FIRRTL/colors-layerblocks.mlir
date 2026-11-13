// RUN: circt-opt %s | circt-opt | FileCheck %s

// Hardware declared inside a layerblock exists only where the layer does, so
// it is at least as colored as the layer whatever its type says.

firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }
  firrtl.module @Child(in %in: !firrtl.uint<8>) {}

  // CHECK-LABEL: firrtl.module @Test
  firrtl.module @Test() {
    %v = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %t = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    %clk = firrtl.wire : !firrtl.colored<clock, @DV>
    %rst = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    %sink = firrtl.wire : !firrtl.colored<uint<8>, @DV>

    // A colored index selects among elements at least as colored.
    %ci = firrtl.wire : !firrtl.colored<uint<2>, @DV>
    %cvec = firrtl.wire : !firrtl.vector<colored<uint<8>, @DV::@Trace>, 4>
    %ce = firrtl.subaccess %cvec[%ci] : !firrtl.vector<colored<uint<8>, @DV::@Trace>, 4>, !firrtl.colored<uint<2>, @DV>
    // CHECK: firrtl.connect %{{.+}}, %v : !firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.colored<uint<8>, @DV>
    firrtl.connect %ce, %v : !firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.colored<uint<8>, @DV>

    firrtl.layerblock @DV {
      // An uncolored wire takes colored data.
      %w = firrtl.wire : !firrtl.uint<8>
      // CHECK: firrtl.connect %w, %v
      firrtl.connect %w, %v : !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>

      // An uncolored register is clocked and reset by colored signals.
      // CHECK: %r = firrtl.reg %clk
      %r = firrtl.reg %clk : !firrtl.colored<clock, @DV>, !firrtl.uint<8>
      // CHECK: %rr = firrtl.regreset %clk, %rst, %v
      %rr = firrtl.regreset %clk, %rst, %v : !firrtl.colored<clock, @DV>, !firrtl.colored<uint<1>, @DV>, !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>

      // An op that spells an uncolored result takes a colored operand.
      // CHECK: firrtl.bitcast %v : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.uint<8>
      %g = firrtl.bitcast %v : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.uint<8>

      // An instance port takes colored data.
      %c_in = firrtl.instance c @Child(in in: !firrtl.uint<8>)
      // CHECK: firrtl.connect %c_in, %v
      firrtl.connect %c_in, %v : !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>

      // A layerblock is a condition colored with its layer, so it may drive
      // a destination declared outside it that is colored at least that.
      // CHECK: firrtl.connect %sink, %w
      firrtl.connect %sink, %w : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>

      // A colored index selects among elements declared in the layerblock.
      %i = firrtl.wire : !firrtl.colored<uint<2>, @DV>
      %vec = firrtl.wire : !firrtl.vector<uint<8>, 4>
      %e = firrtl.subaccess %vec[%i] : !firrtl.vector<uint<8>, 4>, !firrtl.colored<uint<2>, @DV>
      // CHECK: firrtl.connect %{{.+}}, %v : !firrtl.colored<uint<8>, @DV>
      firrtl.connect %e, %v : !firrtl.colored<uint<8>, @DV>

      firrtl.layerblock @DV::@Trace {
        // The deeper of the type's color and the layer's is the one that
        // counts.
        %x = firrtl.wire : !firrtl.colored<uint<8>, @DV>
        // CHECK: firrtl.connect %x, %t
        firrtl.connect %x, %t : !firrtl.colored<uint<8>, @DV>, !firrtl.colored<uint<8>, @DV::@Trace>
      }
    }
  }
}
