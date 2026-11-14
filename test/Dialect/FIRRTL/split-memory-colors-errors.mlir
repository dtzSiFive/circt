// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-split-memory-colors)))' --split-input-file --verify-diagnostics %s

// A file initializes a memory word by word, and each word holds the data of
// every color.
firrtl.circuit "Init" {
  firrtl.layer @DV bind {}
  firrtl.module @Init() {
    // expected-error @below {{cannot split a memory with an initialization file along color lines}}
    %m_r = firrtl.mem Undefined {depth = 4 : i64, init = #firrtl.meminit<"m.hex", false, false>, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
  }
}

// -----

// A debug port reads the memory as one array.
firrtl.circuit "Debug" {
  firrtl.layer @DV bind {}
  firrtl.module @Debug() {
    // expected-error @below {{cannot split a memory with a debug port along color lines}}
    %m_d, %m_r = firrtl.mem Undefined {depth = 4 : i64, name = "m", portNames = ["d", "r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.probe<vector<bundle<x: uint<8>, y: colored<uint<8>, @DV>>, 4>>, !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
  }
}

// -----

// Two sibling colors and no uncolored field leave no part that is the memory
// itself, for a symbol or an annotation to stay on.
firrtl.circuit "Symbol" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Symbol() {
    // expected-error @below {{cannot split a memory with an inner symbol along color lines: no part of the split owns the symbol}}
    %m_r = firrtl.mem sym @m Undefined {depth = 4 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>>
  }
}

// -----

firrtl.circuit "Annotation" {
  firrtl.layer @A bind {}
  firrtl.layer @B bind {}
  firrtl.module @Annotation() {
    // expected-error @below {{cannot split an annotated memory along color lines: no part of the split owns the annotation}}
    %m_r = firrtl.mem Undefined {annotations = [{class = "a"}], depth = 4 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<a: colored<uint<8>, @A>, b: colored<uint<8>, @B>>>
  }
}

// -----

// An annotation on a field of a port is not divided between the parts.
firrtl.circuit "PortField" {
  firrtl.layer @DV bind {}
  firrtl.module @PortField() {
    // expected-error @below {{cannot split a memory with an annotation on a field of a port along color lines}}
    %m_r = firrtl.mem Undefined {depth = 4 : i64, name = "m", portAnnotations = [[{circt.fieldID = 5 : i32, class = "a"}]], portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
  }
}

// -----

// Data that spans the parts has no one part to be read from, so it can only be
// connected, which splits, or read a field at a time.
firrtl.circuit "WholeRead" {
  firrtl.layer @DV bind {}
  firrtl.module @WholeRead() {
    %m_r = firrtl.mem Undefined {depth = 4 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
    %d = firrtl.subfield %m_r[data] : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: bundle<x: uint<8>, y: colored<uint<8>, @DV>>>
    // expected-error @below {{cannot split the memory 'm' along color lines: this use of its port is neither a connect nor an access to one of its fields}}
    %n = firrtl.node %d : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @DV>>
  }
}
