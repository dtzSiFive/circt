// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-lower-colors)))' --split-input-file --verify-diagnostics %s

// A colored port is a signature change that every instantiation site has to
// agree on, and under 'bind' it has no port realization at all.
firrtl.circuit "ColoredPort" {
  firrtl.layer @Debug bind {}
  // expected-error @below {{port 'in' has a layer color}}
  firrtl.module @ColoredPort(in %in: !firrtl.colored<uint<8>, @Debug>) {}
}

// -----

firrtl.circuit "ColoredResultPort" {
  firrtl.layer @Debug bind {}
  // expected-error @below {{port 'out' has a layer color}}
  firrtl.module @ColoredResultPort(out %out: !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>) {}
}

// -----

// A memory moves into a layerblock whole, so one whose data has leaves of
// several colors has no one block to go to.
firrtl.circuit "MixedMem" {
  firrtl.layer @Debug bind {}
  firrtl.module @MixedMem() {
    // expected-error @below {{a memory whose data has more than one layer color is not lowered by this pass}}
    %m_r = firrtl.mem Undefined {depth = 4 : i64, name = "m", portNames = ["r"], readLatency = 0 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<a: uint<8>, b: colored<uint<8>, @Debug>>>
  }
}

// -----

// After the split the elements of a mixed vector live in different layerblocks,
// so there is no single value left for a dynamic index to select from.
firrtl.circuit "MixedSubaccess" {
  firrtl.layer @Debug bind {}
  firrtl.module @MixedSubaccess(in %i: !firrtl.uint<2>) {
    %v = firrtl.wire : !firrtl.vector<bundle<a: uint<8>, b: colored<uint<8>, @Debug>>, 4>
    // expected-error @below {{cannot subaccess a vector whose element type is split along color lines}}
    %0 = firrtl.subaccess %v[%i] : !firrtl.vector<bundle<a: uint<8>, b: colored<uint<8>, @Debug>>, 4>, !firrtl.uint<2>
  }
}

// -----

// The pass runs after ExpandWhens, where last-connect is already resolved.
firrtl.circuit "ColoredWhen" {
  firrtl.layer @Debug bind {}
  firrtl.module @ColoredWhen(in %c: !firrtl.uint<1>) {
    // expected-error @below {{colored hardware inside a 'when' or 'match' is not lowered by this pass}}
    firrtl.when %c : !firrtl.uint<1> {
      %w = firrtl.wire : !firrtl.colored<uint<8>, @Debug>
    }
  }
}

// -----

// An inner symbol names the declaration as a whole, and a split has no single
// declaration left for it to name.
firrtl.circuit "SymbolOnSplit" {
  firrtl.layer @Debug bind {}
  firrtl.module @SymbolOnSplit() {
    // expected-error @below {{cannot split a declaration with an inner symbol along color lines}}
    %w = firrtl.wire sym @w : !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @Debug>>
  }
}

// -----

// Same argument for an annotation.
firrtl.circuit "AnnotationOnSplit" {
  firrtl.layer @Debug bind {}
  firrtl.module @AnnotationOnSplit() {
    // expected-error @below {{cannot split an annotated declaration along color lines}}
    %w = firrtl.wire {annotations = [{class = "circt.test"}]} : !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @Debug>>
  }
}

// -----

// A forceable declaration owns an rwprobe that names it; the split has no one
// place to root that probe.
firrtl.circuit "ForceableSplit" {
  firrtl.layer @Debug bind {}
  firrtl.module @ForceableSplit() {
    // expected-error @below {{cannot split a forceable declaration along color lines}}
    %w, %w_ref = firrtl.wire forceable : !firrtl.colored<uint<8>, @Debug>, !firrtl.rwprobe<colored<uint<8>, @Debug>>
  }
}

// -----

// An instance's colored port that was not lowered is refused at the instance.
firrtl.circuit "ColoredInstance" {
  firrtl.layer @Debug bind {}
  firrtl.extmodule @Ext(in in: !firrtl.colored<uint<8>, @Debug>)
  firrtl.module @ColoredInstance() {
    // expected-error @below {{an instance port has a layer color, which is not supported on an extmodule}}
    %inst_in = firrtl.instance ext @Ext(in in: !firrtl.colored<uint<8>, @Debug>)
  }
}

// -----

// The reset value of a partially colored register has to be partitioned the
// same way the register is, and an unsplit aggregate is not.
firrtl.circuit "MixedRegReset" {
  firrtl.layer @Debug bind {}
  firrtl.module @MixedRegReset(in %clock: !firrtl.clock, in %reset: !firrtl.uint<1>, in %init: !firrtl.bundle<a: uint<8>, b: uint<8>>) {
    // expected-error @below {{the reset value of a partially colored register must be colored the same way the register is}}
    %r = firrtl.regreset %clock, %reset, %init : !firrtl.clock, !firrtl.uint<1>, !firrtl.bundle<a: uint<8>, b: uint<8>>, !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @Debug>>
  }
}

// -----

// A register exists only where its clock exists.  The join is a requirement on
// the declaration, not something the lowering can apply on its own: the
// register's readers already have colors, and moving it under a layer they are
// not under would leave them reading hardware a disabled build deletes.  The
// register verifier rejects this before the pass runs; the pass keeps its own
// check for IR that was never verified.
firrtl.circuit "ColoredClock" {
  firrtl.layer @Debug bind {}
  firrtl.module @ColoredClock() {
    %clock = firrtl.wire : !firrtl.colored<clock, @Debug>
    // expected-error @below {{is clocked by a value colored @Debug, but the register is uncolored: a register must be declared at least as colored as its clock}}
    %r = firrtl.reg %clock : !firrtl.colored<clock, @Debug>, !firrtl.uint<8>
  }
}

// -----

// An enum has one tag, so it cannot be split the way a bundle is.  The
// verifier rejects this before the pass runs; the pass keeps its own check
// for IR that was never verified.
firrtl.circuit "MixedEnum" {
  firrtl.layer @DV bind {}
  firrtl.module @MixedEnum() {
    // expected-error @below {{has an enum whose variants differ in layer color}}
    %e = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @DV>, b: uint<8>>
  }
}

// -----

// A probe of colored hardware needs the probe leg of colored ports.
firrtl.circuit "Probe" {
  firrtl.layer @DV bind {}
  firrtl.module @Probe() {
    %c = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{a probe of colored hardware is not lowered by this pass}}
    %r = firrtl.ref.send %c : !firrtl.colored<uint<8>, @DV>
  }
}

// -----

// So does an rwprobe of it, which names its target by symbol.
firrtl.circuit "RWProbe" {
  firrtl.layer @DV bind {}
  firrtl.module @RWProbe() {
    %c = firrtl.wire sym @c : !firrtl.colored<uint<8>, @DV>
    // expected-error @below {{a probe of colored hardware is not lowered by this pass}}
    %r = firrtl.ref.rwprobe <@RWProbe::@c> : !firrtl.rwprobe<uint<8>, @DV>
  }
}
