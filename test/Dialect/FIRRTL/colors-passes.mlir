// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-expand-whens)))' %s | FileCheck %s --check-prefix=WHENS
// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-imconstprop))' %s | FileCheck %s --check-prefix=IMCP
// RUN: circt-opt --firrtl-imdeadcodeelim %s | FileCheck %s --check-prefix=IMDCE

// The passes that rewrite without a pattern rewriter, so the color-preservation
// listener cannot see them.

firrtl.circuit "Top" {
  firrtl.layer @DV bind {}

  // ExpandWhens turns a `when` context into a mux, which is where the context's
  // color becomes an operand color.  Both the conjoined condition and the mux
  // take their types from inference rather than from the inner condition, so
  // the outer condition's color reaches the mux.
  // WHENS-LABEL: firrtl.module @NestedWhen
  // WHENS: firrtl.and %c1, %c2 : (!firrtl.colored<uint<1>, @DV>, !firrtl.uint<1>) -> !firrtl.colored<uint<1>, @DV>
  // WHENS: firrtl.mux(%c1, {{.*}}) : (!firrtl.colored<uint<1>, @DV>, !firrtl.uint<8>, !firrtl.uint<8>) -> !firrtl.colored<uint<8>, @DV>
  firrtl.module @NestedWhen(in %c1: !firrtl.colored<uint<1>, @DV>, in %c2: !firrtl.uint<1>,
                            in %a: !firrtl.uint<8>, in %b: !firrtl.uint<8>,
                            out %o: !firrtl.colored<uint<8>, @DV>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %w, %a : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.when %c1 : !firrtl.colored<uint<1>, @DV> {
      firrtl.when %c2 : !firrtl.uint<1> {
        firrtl.connect %w, %b : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
      }
    }
    firrtl.matchingconnect %o, %w : !firrtl.colored<uint<8>, @DV>
  }

  // IMConstProp materializes every replacement at the replaced value's own
  // type, and IMDeadCodeElim's constant output ports must do the same: a
  // constant built from its value alone would be uncolored.
  // IMCP-LABEL: firrtl.module private @Child
  // IMDCE-LABEL: firrtl.module @Top
  // IMDCE: firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
  firrtl.module private @Child(out %o: !firrtl.colored<uint<8>, @DV>) {
    %c = firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %o, %c : !firrtl.colored<uint<8>, @DV>
  }

  // IMCP-LABEL: firrtl.module @Top
  // IMCP: %[[C:.+]] = firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
  // IMCP: firrtl.matchingconnect %o, %[[C]]
  firrtl.module @Top(out %o: !firrtl.colored<uint<8>, @DV>) {
    %co = firrtl.instance c @Child(out o: !firrtl.colored<uint<8>, @DV>)
    firrtl.matchingconnect %o, %co : !firrtl.colored<uint<8>, @DV>
  }
}
