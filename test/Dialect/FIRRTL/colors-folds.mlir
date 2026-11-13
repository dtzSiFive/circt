// RUN: circt-opt --canonicalize %s | FileCheck %s
// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-check-color-preservation)))' %s

// A rewrite that hands back an operand can only ever hand back something LESS
// colored than the result it replaces, because an expression's color is the
// join of its operands' colors.  That loss is silent whenever the type
// comparison guarding the rewrite is color-blind, so these are the rewrites
// where the color has to be checked on its own, and what they do instead.

firrtl.circuit "Top" {
  firrtl.layer @DV bind {}

  firrtl.module @Top() {}

  // A constant folded out of a colored expression is materialized at the
  // expression's own type, so it carries the color.  Claiming that a constant
  // exists only under a layer is weaker than the truth -- a constant exists in
  // every build -- so it is sound, and it keeps the value inside the layer it
  // was declared in.
  // CHECK-LABEL: firrtl.module @AndOfColoredZero
  firrtl.module @AndOfColoredZero(in %x: !firrtl.uint<8>,
                                  out %o: !firrtl.colored<uint<8>, @DV>) {
    // CHECK-NEXT: %[[C:.+]] = firrtl.constant 0 : !firrtl.colored<uint<8>, @DV>
    // CHECK-NEXT: firrtl.matchingconnect %o, %[[C]]
    %c = firrtl.constant 0 : !firrtl.colored<uint<8>, @DV>
    %r = firrtl.and %x, %c : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<8>, @DV>
  }

  // The patterns that absorb a constant operand drop that operand's color with
  // it, so they are gated on the constant being no more colored than the value
  // that survives.
  // CHECK-LABEL: firrtl.module @AbsorbColoredZero
  firrtl.module @AbsorbColoredZero(in %x: !firrtl.uint<8>,
                                   out %o: !firrtl.colored<uint<8>, @DV>,
                                   out %p: !firrtl.colored<uint<9>, @DV>,
                                   out %q: !firrtl.colored<uint<8>, @DV>) {
    %c = firrtl.constant 0 : !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.or
    %r = firrtl.or %x, %c : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.add
    %s = firrtl.add %x, %c : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<9>, @DV>
    firrtl.matchingconnect %p, %s : !firrtl.colored<uint<9>, @DV>
    // CHECK: firrtl.xor
    %t = firrtl.xor %x, %c : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %q, %t : !firrtl.colored<uint<8>, @DV>
  }

  // Narrowing a bit extraction to one cat operand drops the colors of the
  // others.
  // CHECK-LABEL: firrtl.module @BitsOfColoredCat
  firrtl.module @BitsOfColoredCat(in %a: !firrtl.colored<uint<4>, @DV>,
                                  in %b: !firrtl.uint<4>,
                                  out %o: !firrtl.colored<uint<4>, @DV>) {
    // CHECK: firrtl.cat
    // CHECK: firrtl.bits
    %cat = firrtl.cat %a, %b : (!firrtl.colored<uint<4>, @DV>, !firrtl.uint<4>) -> !firrtl.colored<uint<8>, @DV>
    %r = firrtl.bits %cat 3 to 0 : (!firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<4>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<4>, @DV>
  }

  // A subaccess result carries the color of its index, so rewriting the index
  // into a static subindex would drop it.
  // CHECK-LABEL: firrtl.module @SubaccessColoredIndex
  firrtl.module @SubaccessColoredIndex(in %v: !firrtl.vector<uint<8>, 4>,
                                       out %o: !firrtl.colored<uint<8>, @DV>) {
    // CHECK: firrtl.subaccess
    %i = firrtl.constant 1 : !firrtl.colored<uint<2>, @DV>
    %r = firrtl.subaccess %v[%i] : !firrtl.vector<uint<8>, 4>, !firrtl.colored<uint<2>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<8>, @DV>
  }

  // Same for a dynamic shift whose amount is colored.
  // CHECK-LABEL: firrtl.module @DShlColoredAmount
  firrtl.module @DShlColoredAmount(in %x: !firrtl.uint<8>,
                                   out %o: !firrtl.colored<uint<11>, @DV>) {
    // CHECK: firrtl.dshl
    %n = firrtl.constant 3 : !firrtl.colored<uint<2>, @DV>
    %r = firrtl.dshl %x, %n : (!firrtl.uint<8>, !firrtl.colored<uint<2>, @DV>) -> !firrtl.colored<uint<11>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<11>, @DV>
  }

  // Gain-only makes an uncolored source legal on a colored sink, but a matching
  // connect requires its operands to be anonymously equivalent, and anonymous
  // equivalence compares colors.  So a connect that crosses colors stays a
  // connect: the extension pattern must not rewrite it into one.
  // CHECK-LABEL: firrtl.module @GainConnect
  firrtl.module @GainConnect(in %x: !firrtl.uint<8>, in %y: !firrtl.uint<4>,
                             out %o: !firrtl.colored<uint<8>, @DV>,
                             out %p: !firrtl.colored<uint<8>, @DV>) {
    // CHECK: firrtl.connect %o, %x
    firrtl.connect %o, %x : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    // CHECK: firrtl.connect %p, %y
    firrtl.connect %p, %y : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<4>
  }

  // A declaration's color is written by the user, never inferred, so forwarding
  // a less colored driver through it would discard the declaration.
  // CHECK-LABEL: firrtl.module @SingleSetWireFromPort
  firrtl.module @SingleSetWireFromPort(in %x: !firrtl.uint<8>,
                                       out %o: !firrtl.colored<uint<8>, @DV>,
                                       out %p: !firrtl.colored<uint<8>, @DV>) {
    // CHECK: firrtl.wire
    %w = firrtl.wire droppable_name : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %w, %x : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.matchingconnect %o, %w : !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %p, %w : !firrtl.colored<uint<8>, @DV>
  }

  // Padding a mux operand up to the mux's width must not make the pad claim the
  // mux's color: the pad's type is inferred from its own input.
  // CHECK-LABEL: firrtl.module @MuxPadColored
  firrtl.module @MuxPadColored(in %s: !firrtl.uint<1>, in %a: !firrtl.uint<4>,
                               in %b: !firrtl.colored<uint<8>, @DV>,
                               out %o: !firrtl.colored<uint<8>, @DV>) {
    // CHECK: firrtl.pad %a, 8 : (!firrtl.uint<4>) -> !firrtl.uint<8>
    // CHECK: firrtl.mux{{.*}} -> !firrtl.colored<uint<8>, @DV>
    %r = firrtl.mux(%s, %a, %b) : (!firrtl.uint<1>, !firrtl.uint<4>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<8>, @DV>
  }

  // Width extension is gated on a type mismatch, and a color is not a width.
  // If it were counted as one, the pattern would insert a pad that immediately
  // folds away and the pair would not converge.
  // CHECK-LABEL: firrtl.module @NoExtensionForColorAlone
  firrtl.module @NoExtensionForColorAlone(in %x: !firrtl.uint<8>,
                                          in %y: !firrtl.colored<uint<8>, @DV>,
                                          out %o: !firrtl.colored<uint<8>, @DV>) {
    // CHECK-NOT: firrtl.pad
    %r = firrtl.and %x, %y : (!firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>) -> !firrtl.colored<uint<8>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<8>, @DV>
  }
}
