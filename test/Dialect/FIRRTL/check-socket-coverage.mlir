// RUN: circt-opt %s -split-input-file --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-check-socket-coverage)))' | FileCheck %s
// Positive cases: coverage-clean designs pass through unchanged.

// The RFC 5.1 delegation chain: Leaf exports, Mid delegates, Top drives.
// Every capability is consumed exactly once at every level.
// CHECK-LABEL: firrtl.circuit "DelegationChain"
firrtl.circuit "DelegationChain" {
  firrtl.layer @S bind {}
  // CHECK: firrtl.module @Leaf
  firrtl.module @Leaf(out %freeze_cap: !firrtl.socket<uint<1>, @S>) {
    %freeze, %cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %freeze_cap, %cap : !firrtl.socket<uint<1>, @S>
  }
  // CHECK: firrtl.module @Mid
  firrtl.module @Mid(out %freeze_cap: !firrtl.socket<uint<1>, @S>) {
    %leaf_freeze_cap = firrtl.instance leaf @Leaf(out freeze_cap: !firrtl.socket<uint<1>, @S>)
    firrtl.socket.delegate %freeze_cap, %leaf_freeze_cap : !firrtl.socket<uint<1>, @S>
  }
  // CHECK: firrtl.module @DelegationChain
  firrtl.module @DelegationChain() {
    %mid_freeze_cap = firrtl.instance mid @Mid(out freeze_cap: !firrtl.socket<uint<1>, @S>)
    %c0 = firrtl.constant 0 : !firrtl.uint<1>
    firrtl.layerblock @S {
      firrtl.drive %mid_freeze_cap, %c0 : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// Locally driven socket: legal, degenerate.
// CHECK-LABEL: firrtl.circuit "LocalDrive"
firrtl.circuit "LocalDrive" {
  firrtl.layer @S bind {}
  firrtl.module @LocalDrive() {
    %val, %cap = firrtl.socket : !firrtl.uint<2>, !firrtl.socket<uint<2>, @S>
    %c0 = firrtl.constant 0 : !firrtl.uint<2>
    firrtl.layerblock @S {
      firrtl.drive %cap, %c0 : !firrtl.uint<2>, !firrtl.socket<uint<2>, @S>
      %w = firrtl.wire : !firrtl.uint<2>
      firrtl.matchingconnect %w, %val : !firrtl.uint<2>
    }
  }
}

// -----

// Public module with an exported socket port: allowed with no diagnostic;
// this is the documented port-ABI trust class.
// CHECK-LABEL: firrtl.circuit "PublicExport"
firrtl.circuit "PublicExport" {
  firrtl.layer @S bind {}
  firrtl.module @PublicExport(out %cap_port: !firrtl.socket<uint<8>, @S>) {
    %val, %cap = firrtl.socket : !firrtl.uint<8>, !firrtl.socket<uint<8>, @S>
    firrtl.socket.delegate %cap_port, %cap : !firrtl.socket<uint<8>, @S>
  }
}

// -----

// Two instances of the same child: the affine handle means each instance's
// obligation is separate, and each may be discharged independently.
// CHECK-LABEL: firrtl.circuit "TwoInstances"
firrtl.circuit "TwoInstances" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<1>, @S>) {
    %v, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @S>
  }
  firrtl.module @TwoInstances(in %a: !firrtl.uint<1>, in %b: !firrtl.uint<1>) {
    %l0 = firrtl.instance l0 @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
    %l1 = firrtl.instance l1 @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
    firrtl.layerblock @S {
      firrtl.drive %l0, %a : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
    firrtl.layerblock @S {
      firrtl.drive %l1, %b : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// Multiple sockets in one module, mixed dispositions: one exported, one
// driven locally.
// CHECK-LABEL: firrtl.circuit "MixedDispositions"
firrtl.circuit "MixedDispositions" {
  firrtl.layer @S bind {}
  firrtl.module @MixedDispositions(in %x: !firrtl.uint<4>,
                                   out %out_cap: !firrtl.socket<uint<4>, @S>) {
    %v0, %c0 = firrtl.socket : !firrtl.uint<4>, !firrtl.socket<uint<4>, @S>
    %v1, %c1 = firrtl.socket : !firrtl.uint<4>, !firrtl.socket<uint<4>, @S>
    firrtl.socket.delegate %out_cap, %c0 : !firrtl.socket<uint<4>, @S>
    firrtl.layerblock @S {
      firrtl.drive %c1, %x : !firrtl.uint<4>, !firrtl.socket<uint<4>, @S>
    }
  }
}

// -----

// A socket-typed wire is a delegation hop: one define routes a capability
// into it (its arrival), and its held capability is driven onward -- two
// legal roles on the same value, not a double drive.
// CHECK-LABEL: firrtl.circuit "WireHop"
firrtl.circuit "WireHop" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<1>, @S>) {
    %d, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @S>
  }
  // CHECK: firrtl.module @WireHop
  firrtl.module @WireHop() {
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
    %w = firrtl.wire : !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %w, %leaf_cap : !firrtl.socket<uint<1>, @S>
    %z = firrtl.constant 0 : !firrtl.uint<1>
    firrtl.layerblock @S {
      firrtl.drive %w, %z : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// A multi-hop chain of wires (wire -> wire -> drive) is coverage-clean:
// each wire independently satisfies the arrival-then-consumption law.
// CHECK-LABEL: firrtl.circuit "MultiHopWire"
firrtl.circuit "MultiHopWire" {
  firrtl.layer @S bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<1>, @S>) {
    %d, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @S>
  }
  // CHECK: firrtl.module @MultiHopWire
  firrtl.module @MultiHopWire() {
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @S>)
    %w1 = firrtl.wire : !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %w1, %leaf_cap : !firrtl.socket<uint<1>, @S>
    %w2 = firrtl.wire : !firrtl.socket<uint<1>, @S>
    firrtl.socket.delegate %w2, %w1 : !firrtl.socket<uint<1>, @S>
    %z = firrtl.constant 0 : !firrtl.uint<1>
    firrtl.layerblock @S {
      firrtl.drive %w2, %z : !firrtl.uint<1>, !firrtl.socket<uint<1>, @S>
    }
  }
}

// -----

// A colored socket's obligation is dischargeable from inside its color.
// An instance under a layer block, with the socket colored to match: the
// checker raises the obligation at the instance and a matching layer block
// answers it.
// CHECK-LABEL: firrtl.circuit "ColoredInLayerBlock"
firrtl.circuit "ColoredInLayerBlock" {
  firrtl.layer @Test bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
  }
  // CHECK: firrtl.module @ColoredInLayerBlock
  firrtl.module @ColoredInLayerBlock(in %v: !firrtl.uint<8>) {
    firrtl.layerblock @Test {
      // CHECK: firrtl.instance leaf
      %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
      // CHECK: firrtl.drive %leaf_cap, %v
      firrtl.drive %leaf_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// Color rides a delegation chain unchanged, and a wire hop carries it
// too: the whole chain is one color, end to end.
// CHECK-LABEL: firrtl.circuit "ColoredChain"
firrtl.circuit "ColoredChain" {
  firrtl.layer @Test bind {}
  firrtl.module @Leaf(out %cap: !firrtl.socket<uint<8>, @Test>) {
    %cfg, %cfg_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %cfg_cap : !firrtl.socket<uint<8>, @Test>
  }
  firrtl.module @Mid(out %cap: !firrtl.socket<uint<8>, @Test>) {
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<8>, @Test>)
    // CHECK: %hop = firrtl.wire : !firrtl.socket<uint<8>, @Test>
    %hop = firrtl.wire : !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %hop, %leaf_cap : !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cap, %hop : !firrtl.socket<uint<8>, @Test>
  }
  // CHECK: firrtl.module @ColoredChain
  firrtl.module @ColoredChain(in %v: !firrtl.uint<8>) {
    %mid_cap = firrtl.instance mid @Mid(out cap: !firrtl.socket<uint<8>, @Test>)
    firrtl.layerblock @Test {
      // CHECK: firrtl.drive %mid_cap, %v
      firrtl.drive %mid_cap, %v : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}

// -----

// The consumer shape, colored end to end: a Dut declares a colored
// socket, its only reader is inside a matching layer block, and the
// claim above it sits in a matching layer block too.  Three laws agree
// at once -- the read rule, the drive-color equality, and exactly-once.
// CHECK-LABEL: firrtl.circuit "ColoredConsumer"
firrtl.circuit "ColoredConsumer" {
  firrtl.layer @Test bind {}
  firrtl.module @Dut(in %clock: !firrtl.clock, in %events: !firrtl.uint<8>,
                     out %cfg_s: !firrtl.socket<uint<8>, @Test>) {
    %thresh, %thresh_cap = firrtl.socket interesting_name : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    firrtl.socket.delegate %cfg_s, %thresh_cap : !firrtl.socket<uint<8>, @Test>
    // CHECK: firrtl.layerblock @Test
    firrtl.layerblock @Test {
      // CHECK: firrtl.gt %events, %thresh
      %over = firrtl.gt %events, %thresh : (!firrtl.uint<8>, !firrtl.uint<8>) -> !firrtl.uint<1>
      firrtl.printf %clock, %over, "over: %d\0A" (%events) : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<8>
    }
  }
  // CHECK: firrtl.module @ColoredConsumer
  firrtl.module @ColoredConsumer(in %clock: !firrtl.clock, in %events: !firrtl.uint<8>,
                                 in %t_thresh: !firrtl.uint<8>) {
    %dut_clock, %dut_events, %dut_cfg_s = firrtl.instance dut @Dut(
        in clock: !firrtl.clock, in events: !firrtl.uint<8>,
        out cfg_s: !firrtl.socket<uint<8>, @Test>)
    firrtl.matchingconnect %dut_clock, %clock : !firrtl.clock
    firrtl.matchingconnect %dut_events, %events : !firrtl.uint<8>
    firrtl.layerblock @Test {
      // CHECK: firrtl.drive %dut_cfg_s, %t_thresh
      firrtl.drive %dut_cfg_s, %t_thresh : !firrtl.uint<8>, !firrtl.socket<uint<8>, @Test>
    }
  }
}
