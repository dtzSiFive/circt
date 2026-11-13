// RUN: circt-opt %s -split-input-file --pass-pipeline='builtin.module(firrtl.circuit(firrtl-imdeadcodeelim))' | FileCheck %s

// A dead socket dies whole -- declaration, delegate, port and drive together
// -- never partially.  Here the leaf's data feeds only a dead node.
// CHECK-LABEL: firrtl.circuit "DeadChain"
firrtl.circuit "DeadChain" {
  firrtl.layer @A bind {}
  // CHECK-NOT: firrtl.socket
  // CHECK-NOT: firrtl.drive
  firrtl.module private @Leaf(out %cap: !firrtl.socket<uint<1>, @A>) {
    firrtl.layerblock @A {
      %s, %s_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.socket.delegate %cap, %s_cap : !firrtl.socket<uint<1>, @A>
      %n = firrtl.node %s : !firrtl.uint<1>
    }
  }
  firrtl.module @DeadChain(in %x: !firrtl.uint<1>) {
    %leaf_cap = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @A>)
    firrtl.layerblock @A {
      firrtl.drive %leaf_cap, %x : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    }
  }
}

// -----

// A socket whose data reaches a public output is live end to end: the
// declaration, the delegate and the drive all survive.
// CHECK-LABEL: firrtl.circuit "ExportChainLive"
firrtl.circuit "ExportChainLive" {
  firrtl.layer @A bind {}
  // CHECK: firrtl.module private @Leaf
  // CHECK: firrtl.socket
  // CHECK: firrtl.socket.delegate
  firrtl.module private @Leaf(out %cap: !firrtl.socket<uint<1>, @A>, out %val: !firrtl.colored<uint<1>, @A>) {
    firrtl.layerblock @A {
      %s, %s_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.socket.delegate %cap, %s_cap : !firrtl.socket<uint<1>, @A>
      firrtl.connect %val, %s : !firrtl.colored<uint<1>, @A>, !firrtl.uint<1>
    }
  }
  // CHECK: firrtl.module @ExportChainLive
  // CHECK: firrtl.drive %leaf_cap, %x
  firrtl.module @ExportChainLive(in %x: !firrtl.uint<1>, out %out: !firrtl.colored<uint<1>, @A>) {
    %leaf_cap, %leaf_val = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @A>, out val: !firrtl.colored<uint<1>, @A>)
    firrtl.layerblock @A {
      firrtl.drive %leaf_cap, %x : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
    }
    firrtl.matchingconnect %out, %leaf_val : !firrtl.colored<uint<1>, @A>
  }
}
