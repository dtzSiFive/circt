// RUN: circt-opt %s -split-input-file --cse --canonicalize | FileCheck %s

// CSE regression: a socket is an object declaration, not a value
// computation; two structurally identical sockets are two distinct sinks
// and must never merge.
// CHECK-LABEL: firrtl.circuit "TwoSockets"
firrtl.circuit "TwoSockets" {
  firrtl.layer @A bind {}
  firrtl.module @TwoSockets(in %a: !firrtl.uint<1>, in %b: !firrtl.uint<1>,
                            out %x: !firrtl.colored<uint<1>, @A>,
                            out %y: !firrtl.colored<uint<1>, @A>) {
    firrtl.layerblock @A {
      // CHECK: %s0, %s0_cap = firrtl.socket
      // CHECK: %s1, %s1_cap = firrtl.socket
      %s0, %s0_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      %s1, %s1_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.drive %s0_cap, %a : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.drive %s1_cap, %b : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.connect %x, %s0 : !firrtl.colored<uint<1>, @A>, !firrtl.uint<1>
      firrtl.connect %y, %s1 : !firrtl.colored<uint<1>, @A>, !firrtl.uint<1>
    }
  }
}

// -----

// A droppable-named node of the socket's data folds away (droppable means
// droppable, same as over a wire); the socket itself survives with its own
// name -- it is a declaration, not foldable dataflow.
// CHECK-LABEL: firrtl.circuit "NodeNameFolds"
firrtl.circuit "NodeNameFolds" {
  firrtl.layer @A bind {}
  firrtl.module @NodeNameFolds(in %a: !firrtl.uint<1>,
                               out %x: !firrtl.colored<uint<1>, @A>) {
    firrtl.layerblock @A {
      // CHECK: %s, %s_cap = firrtl.socket
      %s, %s_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.drive %s_cap, %a : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      // CHECK-NOT: firrtl.node
      // CHECK: firrtl.connect %x, %s
      %interesting = firrtl.node %s : !firrtl.uint<1>
      firrtl.connect %x, %interesting : !firrtl.colored<uint<1>, @A>, !firrtl.uint<1>
    }
  }
}
