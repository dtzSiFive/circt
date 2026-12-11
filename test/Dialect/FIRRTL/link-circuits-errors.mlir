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
    // expected-error @below {{cannot link firrtl.extmodule "B" to its definition: port "o" has type '!firrtl.uint<1>' in the declaration and '!firrtl.uint<2>' in the definition}}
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
    // expected-error @below {{port 0 is named "x" in the declaration and "o" in the definition}}
    firrtl.extmodule private @B(out x: !firrtl.uint<1>)
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B(out %o: !firrtl.uint<1>) {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{declaration has 0 ports, definition has 1}}
    firrtl.extmodule private @B()
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B(out %o: !firrtl.uint<1>) {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{port "o" has a different direction}}
    firrtl.extmodule private @B(in o: !firrtl.uint<1>)
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B(out %o: !firrtl.uint<1>) {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{cannot link extmodule "B" to its definition: a module has no parameters}}
    firrtl.extmodule private @B<W: i32 = 1>()
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B() {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{cannot link extmodule "B" to its definition: its defname "C" names a different module}}
    firrtl.extmodule private @B() attributes {defname = "C"}
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B() {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{annotation "circt.test" on the declaration cannot be moved to the definition}}
    firrtl.extmodule private @B() attributes {annotations = [{class = "circt.test"}]}
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B() {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{port "i" has inner symbol #hw<innerSym@s> which the definition does not have}}
    firrtl.extmodule private @B(in i: !firrtl.uint<1> sym @s)
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.module @B(in %i: !firrtl.uint<1>) {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{extclass "Info" matches a class in more than one circuit}}
    firrtl.extclass @Info()
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{class defined here}}
    firrtl.class private @Info() {}
    firrtl.module @B() {}
  }
  firrtl.circuit "C" {
    // expected-note @below {{class defined here}}
    firrtl.class private @Info() {}
    firrtl.module @C() {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-error @below {{cannot link firrtl.extclass "Info" to its definition: port "x" has type '!firrtl.integer' in the declaration and '!firrtl.string' in the definition}}
    firrtl.extclass @Info(out x: !firrtl.integer)
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-note @below {{definition here}}
    firrtl.class private @Info(out %x: !firrtl.string) {}
    firrtl.module @B() {}
  }
}

// -----

module {
  firrtl.circuit "A" {
    // expected-note @below {{colliding firrtl.option here}}
    firrtl.option @Platform {
      firrtl.option_case @FPGA
    }
    firrtl.module @A() {}
  }
  firrtl.circuit "B" {
    // expected-error @below {{firrtl.option "Platform" collides with a symbol of another circuit and cannot be linked to it}}
    firrtl.option @Platform {
      firrtl.option_case @ASIC
    }
    firrtl.module @B() {}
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

// -----

module {
  firrtl.circuit "A" attributes {select_inst_choice = ["Platform=FPGA"]} {
    firrtl.module @A() {}
  }
  // expected-error @below {{circuit attribute 'select_inst_choice' differs from base circuit 'A'}}
  firrtl.circuit "B" {
    firrtl.module @B() {}
  }
}
