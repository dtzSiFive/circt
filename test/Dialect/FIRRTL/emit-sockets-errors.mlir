// RUN: circt-translate --export-firrtl --verify-diagnostics %s

// Sockets exist only inside the compiler, so they have no .fir spelling.

firrtl.circuit "Top" {
  firrtl.layer @A bind {}
  // expected-error @below {{'firrtl.module' op has a socket, which has no .fir spelling}}
  firrtl.module @Top(out %cap: !firrtl.socket<uint<1>, @A>) {
    firrtl.layerblock @A {
      %s, %s_cap = firrtl.socket : !firrtl.uint<1>, !firrtl.socket<uint<1>, @A>
      firrtl.socket.delegate %cap, %s_cap : !firrtl.socket<uint<1>, @A>
    }
  }
}
