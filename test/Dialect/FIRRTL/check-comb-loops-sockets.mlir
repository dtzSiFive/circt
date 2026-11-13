// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-check-comb-loops))' -split-input-file -verify-diagnostics %s

// A drive from above can close a combinational loop through the capability
// chain: leaf data feeds an output combinationally, and the parent drives
// the capability from a function of that output.  The checker sees the
// capability edges itself (drive: src -> dest; socket routing delegate:
// src -> dest; socket decl: cap -> data; socket ports carry flow INTO the
// module even though the capability port is an output).

firrtl.circuit "SocketLoop" {
  firrtl.layer @A bind {}
  firrtl.module private @Leaf(out %cap: !firrtl.socket<uint<1>, @A>, out %q: !firrtl.colored<uint<1>, @A>) {
    firrtl.layerblock @A {
      %d, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @A>
      firrtl.connect %q, %d : !firrtl.colored<uint<1>, @A>, !firrtl.uint<1>
    }
  }
  // expected-error @below {{detected combinational cycle}}
  firrtl.module @SocketLoop() {
    %leaf_cap, %leaf_q = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @A>, out q: !firrtl.colored<uint<1>, @A>)
    %n = firrtl.node %leaf_q : !firrtl.colored<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.drive %leaf_cap, %n : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    }
  }
}

// -----

// Negative: the same shape broken by a register at the drive site.
firrtl.circuit "SocketLoopBrokenByReg" {
  firrtl.layer @A bind {}
  firrtl.module private @Leaf(out %cap: !firrtl.socket<uint<1>, @A>, out %q: !firrtl.colored<uint<1>, @A>) {
    firrtl.layerblock @A {
      %d, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @A>
      firrtl.connect %q, %d : !firrtl.colored<uint<1>, @A>, !firrtl.uint<1>
    }
  }
  firrtl.module @SocketLoopBrokenByReg(in %clock: !firrtl.clock) {
    %leaf_cap, %leaf_q = firrtl.instance leaf @Leaf(out cap: !firrtl.socket<uint<1>, @A>, out q: !firrtl.colored<uint<1>, @A>)
    %reg = firrtl.reg %clock : !firrtl.clock, !firrtl.colored<uint<1>, @A>
    firrtl.connect %reg, %leaf_q : !firrtl.colored<uint<1>, @A>, !firrtl.colored<uint<1>, @A>
    firrtl.layerblock @A {
      firrtl.drive %leaf_cap, %reg : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    }
  }
}

// -----

// Negative: leaf registers the socket value before the output, so the
// through-module path is sequential even though the parent ties output
// to drive.
firrtl.circuit "SocketLoopBrokenInLeaf" {
  firrtl.layer @A bind {}
  firrtl.module private @Leaf(in %clock: !firrtl.clock, out %cap: !firrtl.socket<uint<1>, @A>, out %q: !firrtl.colored<uint<1>, @A>) {
    firrtl.layerblock @A {
      %d, %c = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.socket.delegate %cap, %c : !firrtl.socket<uint<1>, @A>
      %reg = firrtl.reg %clock : !firrtl.clock, !firrtl.uint<1>
      firrtl.matchingconnect %reg, %d : !firrtl.uint<1>
      firrtl.connect %q, %reg : !firrtl.colored<uint<1>, @A>, !firrtl.uint<1>
    }
  }
  firrtl.module @SocketLoopBrokenInLeaf(in %clock: !firrtl.clock) {
    %leaf_clock, %leaf_cap, %leaf_q = firrtl.instance leaf @Leaf(in clock: !firrtl.clock, out cap: !firrtl.socket<uint<1>, @A>, out q: !firrtl.colored<uint<1>, @A>)
    firrtl.matchingconnect %leaf_clock, %clock : !firrtl.clock
    firrtl.layerblock @A {
      firrtl.drive %leaf_cap, %leaf_q : !firrtl.colored<uint<1>, @A>, !firrtl.socket<uint<1>, @A>
    }
  }
}
