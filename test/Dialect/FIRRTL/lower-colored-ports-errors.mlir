// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-lower-colored-ports))' -split-input-file -verify-diagnostics %s

// An instance choice is not rewritten, so a module with a colored port may
// not be one of its alternatives.
firrtl.circuit "Choice" {
  firrtl.layer @A bind {}
  firrtl.option @Platform {
    firrtl.option_case @FPGA
  }
  firrtl.module private @Default(in %i: !firrtl.colored<uint<8>, @A>) {}
  firrtl.module private @FPGA(in %i: !firrtl.colored<uint<8>, @A>) {}
  firrtl.module @Choice() {
    // expected-error @below {{instantiates a module with a colored port; realizing colored ports through an instance choice is not implemented}}
    %c_i = firrtl.instance_choice c @Default alternatives @Platform { @FPGA -> @FPGA } (in i: !firrtl.colored<uint<8>, @A>)
  }
}
