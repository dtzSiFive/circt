// RUN: circt-opt -pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-register-optimizer)))' %s | FileCheck %s

// RegisterOptimizer replaces a register by the constant it is written with or
// holds from time zero.  The replacement has to keep the register's layer
// color.
firrtl.circuit "ConstantWrite" {
  firrtl.layer @DV bind {}

  // Written only by an uncolored constant: the constant does not carry the
  // register's color, so the register stays.
  // CHECK-LABEL: firrtl.module @ConstantWrite
  // CHECK: %r = firrtl.reg %clock : !firrtl.clock, !firrtl.colored<uint<8>, @DV>
  firrtl.module @ConstantWrite(in %clock: !firrtl.clock, out %o: !firrtl.colored<uint<8>, @DV>) {
    %c = firrtl.constant 5 : !firrtl.uint<8>
    %r = firrtl.reg %clock : !firrtl.clock, !firrtl.colored<uint<8>, @DV>
    firrtl.connect %r, %c : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.connect %o, %r : !firrtl.colored<uint<8>, @DV>, !firrtl.colored<uint<8>, @DV>
  }

  // Written only by itself, with a time-zero value: the register becomes that
  // value as a constant of the register's own type, color included.
  // CHECK-LABEL: firrtl.module @SelfWriteInitial
  // CHECK-NOT: firrtl.reg
  // CHECK: %[[C:.+]] = firrtl.constant 1 : !firrtl.colored<uint<1>, @DV>
  // CHECK: firrtl.matchingconnect %o, %[[C]]
  firrtl.module @SelfWriteInitial(in %clock: !firrtl.clock, out %o: !firrtl.colored<uint<1>, @DV>) {
    %r = firrtl.reg %clock {initial = 1 : ui1} : !firrtl.clock, !firrtl.colored<uint<1>, @DV>
    firrtl.matchingconnect %r, %r : !firrtl.colored<uint<1>, @DV>
    firrtl.matchingconnect %o, %r : !firrtl.colored<uint<1>, @DV>
  }
}
