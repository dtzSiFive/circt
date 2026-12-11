// RUN: circt-opt %s --pass-pipeline='builtin.module(firrtl-link-circuits{base-circuit=A mangle-colliding-only=true})' --split-input-file --verify-diagnostics

// expected-error @below {{base circuit 'A' not found}}
module {
  firrtl.circuit "B" {
    firrtl.module @B() {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{cannot link extmodule "B" to its definition: ports differ}}
    firrtl.extmodule private @B(out o: !firrtl.uint<1>)
    firrtl.module @A() {
      %b_o = firrtl.instance b @B(out o: !firrtl.uint<1>)
    }
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B(out %o: !firrtl.uint<2>) {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-note @below {{colliding firrtl.module here}}
    firrtl.module @Common() {}
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-error @below {{firrtl.module "Common" collides with a symbol of another circuit and cannot be linked to it}}
    firrtl.module @Common() {}
    firrtl.module @B() {}
  }
}
