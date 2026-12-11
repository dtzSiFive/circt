// RUN: circt-opt %s --pass-pipeline='builtin.module(firrtl-link-circuits{base-circuit=A mangle-colliding-only=true})' --split-input-file | FileCheck %s
// RUN: circt-opt %s --pass-pipeline='builtin.module(firrtl-link-circuits{base-circuit=A})' --split-input-file | FileCheck %s --check-prefix=ALL
// RUN: circt-opt %s --pass-pipeline='builtin.module(firrtl-link-circuits{base-circuit=A mangle-colliding-only=true internalize=true})' --split-input-file | FileCheck %s --check-prefix=INT

// Only private symbols whose names collide are renamed.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         firrtl.module private @Unique()
// CHECK:         firrtl.module private @A_Helper()
// CHECK:         firrtl.module @A()
// CHECK-NEXT:      firrtl.instance unique @Unique()
// CHECK-NEXT:      firrtl.instance helper @A_Helper()
// CHECK:         firrtl.module private @B_Helper()
// CHECK:         firrtl.module @B()
// CHECK-NEXT:      firrtl.instance helper @B_Helper()
// ALL-LABEL: firrtl.circuit "A"
// ALL:         firrtl.module private @A_Unique()
// ALL:         firrtl.module private @A_Helper()
// ALL:         firrtl.module private @B_Helper()
// Internalizing makes the public modules of other circuits private.
// INT-LABEL: firrtl.circuit "A"
// INT:         firrtl.module @A()
// INT:         firrtl.module private @B()
module {
  firrtl.circuit "A" {
    firrtl.module private @Unique() {}
    firrtl.module private @Helper() {}
    firrtl.module @A() {
      firrtl.instance unique @Unique()
      firrtl.instance helper @Helper()
    }
  }
  firrtl.circuit "B" {
    firrtl.module private @Helper() {}
    firrtl.module @B() {
      firrtl.instance helper @Helper()
    }
  }
}

// -----

// A renamed class is renamed inside every type that names it.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         firrtl.class private @A_Info(out %x: !firrtl.integer)
// CHECK:         firrtl.class private @A_Holder(out %infos: !firrtl.list<class<@A_Info(out x: !firrtl.integer)>>)
// CHECK-NEXT:      %info = firrtl.object @A_Info(out x: !firrtl.integer)
// CHECK-NEXT:      %0 = firrtl.list.create %info : !firrtl.list<class<@A_Info(out x: !firrtl.integer)>>
// CHECK:         firrtl.module @A(out %holder: !firrtl.class<@A_Holder(out infos: !firrtl.list<class<@A_Info(out x: !firrtl.integer)>>)>)
// CHECK:         firrtl.class private @B_Info()
module {
  firrtl.circuit "A" {
    firrtl.class private @Info(out %x: !firrtl.integer) {
      %0 = firrtl.integer 1
      firrtl.propassign %x, %0 : !firrtl.integer
    }
    firrtl.class private @Holder(out %infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>) {
      %info = firrtl.object @Info(out x: !firrtl.integer)
      %0 = firrtl.list.create %info : !firrtl.list<class<@Info(out x: !firrtl.integer)>>
      firrtl.propassign %infos, %0 : !firrtl.list<class<@Info(out x: !firrtl.integer)>>
    }
    firrtl.module @A(out %holder: !firrtl.class<@Holder(out infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>)>) {
      %h = firrtl.object @Holder(out infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>)
      firrtl.propassign %holder, %h : !firrtl.class<@Holder(out infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>)>
    }
  }
  firrtl.circuit "B" {
    firrtl.class private @Info() {}
    firrtl.class private @Holder() {}
    firrtl.module @B() {}
  }
}

// -----

// An extclass links to the class of the same name in another circuit.
// The class keeps its name even when every private symbol is renamed.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK-NOT:     firrtl.extclass
// CHECK:         firrtl.module @A
// CHECK:         firrtl.class private @Info(out %x: !firrtl.integer)
// ALL-LABEL: firrtl.circuit "A"
// ALL-NOT:     firrtl.extclass
// ALL:         firrtl.class private @Info(out %x: !firrtl.integer)
module {
  firrtl.circuit "A" {
    firrtl.extclass @Info(out x: !firrtl.integer)
    firrtl.extmodule private @B(out info: !firrtl.class<@Info(out x: !firrtl.integer)>)
    firrtl.module @A(out %x: !firrtl.integer) {
      %b_info = firrtl.instance b @B(out info: !firrtl.class<@Info(out x: !firrtl.integer)>)
      %0 = firrtl.object.subfield %b_info[x] : !firrtl.class<@Info(out x: !firrtl.integer)>
      firrtl.propassign %x, %0 : !firrtl.integer
    }
  }
  firrtl.circuit "B" {
    firrtl.class private @Info(out %x: !firrtl.integer) {
      %0 = firrtl.integer 1
      firrtl.propassign %x, %0 : !firrtl.integer
    }
    firrtl.module @B(out %info: !firrtl.class<@Info(out x: !firrtl.integer)>) {
      %0 = firrtl.object @Info(out x: !firrtl.integer)
      firrtl.propassign %info, %0 : !firrtl.class<@Info(out x: !firrtl.integer)>
    }
  }
}

// -----

// Trackers on an extmodule move to the module it links to.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         hw.hierpath private @nla [@A::@b, @B]
// CHECK:         firrtl.module @B(in %i: !firrtl.uint<1> [{class = "circt.tracker", id = distinct[0]<>}])
// CHECK-SAME:      attributes {annotations = [{circt.nonlocal = @nla, class = "circt.tracker", id = distinct[1]<>}]}
module {
  firrtl.circuit "A" {
    hw.hierpath private @nla [@A::@b, @B]
    firrtl.extmodule private @B(in i: !firrtl.uint<1> [{class = "circt.tracker", id = distinct[0]<>}]) attributes {annotations = [{circt.nonlocal = @nla, class = "circt.tracker", id = distinct[1]<>}]}
    firrtl.module @A(out %p: !firrtl.path, out %q: !firrtl.path) {
      firrtl.instance b sym @b @B(in i: !firrtl.uint<1>)
      %0 = firrtl.path reference distinct[0]<>
      %1 = firrtl.path instance distinct[1]<>
      firrtl.propassign %p, %0 : !firrtl.path
      firrtl.propassign %q, %1 : !firrtl.path
    }
  }
  firrtl.circuit "B" {
    firrtl.module @B(in %i: !firrtl.uint<1>) {}
  }
}

// -----

// Extmodules that differ only in parameters are distinct blackboxes.
// The later one is renamed; its defname is unchanged.
// Equivalent extmodules merge, keeping the annotations of both.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         firrtl.extmodule private @Reader<FORMAT: none = "a=%d">
// CHECK-SAME:      annotations = [{class = "a"}, {class = "b"}]
// CHECK-SAME:      defname = "plusarg_reader"
// CHECK:         firrtl.module @A()
// CHECK-NEXT:      firrtl.instance r @Reader()
// CHECK:         firrtl.extmodule private @B_Reader<FORMAT: none = "b=%d">
// CHECK-SAME:      defname = "plusarg_reader"
// CHECK:         firrtl.module @B()
// CHECK-NEXT:      firrtl.instance r @B_Reader()
// CHECK-NOT:     firrtl.extmodule
// CHECK:         firrtl.module @C()
// CHECK-NEXT:      firrtl.instance r @Reader()
module {
  firrtl.circuit "A" {
    firrtl.extmodule private @Reader<FORMAT: none = "a=%d">() attributes {annotations = [{class = "a"}], defname = "plusarg_reader"}
    firrtl.module @A() {
      firrtl.instance r @Reader()
    }
  }
  firrtl.circuit "B" {
    firrtl.extmodule private @Reader<FORMAT: none = "b=%d">() attributes {defname = "plusarg_reader"}
    firrtl.module @B() {
      firrtl.instance r @Reader()
    }
  }
  firrtl.circuit "C" {
    firrtl.extmodule private @Reader<FORMAT: none = "a=%d">() attributes {annotations = [{class = "a"}, {class = "b"}], defname = "plusarg_reader"}
    firrtl.module @C() {
      firrtl.instance r @Reader()
    }
  }
}

// -----

// Equivalent options and domains declared by several circuits merge.
// Circuit configuration attributes carry over.
// CHECK-LABEL: firrtl.circuit "A" attributes {select_inst_choice = ["Platform=FPGA"]}
// CHECK-COUNT-1: firrtl.option @Platform
// CHECK-COUNT-1: firrtl.domain @ClockDomain
// CHECK-NOT:     firrtl.option @
// CHECK-NOT:     firrtl.domain @
module {
  firrtl.circuit "A" attributes {select_inst_choice = ["Platform=FPGA"]} {
    firrtl.option @Platform {
      firrtl.option_case @FPGA
      firrtl.option_case @ASIC
    }
    firrtl.domain @ClockDomain [#firrtl.domain.field<"name", !firrtl.string>]
    firrtl.module @A() {}
  }
  firrtl.circuit "B" attributes {select_inst_choice = ["Platform=FPGA"]} {
    firrtl.option @Platform {
      firrtl.option_case @FPGA
      firrtl.option_case @ASIC
    }
    firrtl.domain @ClockDomain [#firrtl.domain.field<"name", !firrtl.string>]
    firrtl.module @B() {}
  }
}

// -----

// Identical circuit annotations are kept once.
// CHECK-LABEL: firrtl.circuit "A" attributes {annotations = [{class = "a"}, {class = "b", target = "~A|A"}, {class = "b", target = "~A|B"}]}
module {
  firrtl.circuit "A" attributes {annotations = [{class = "a"}, {class = "b", target = "~A|A"}]} {
    firrtl.module @A() {}
  }
  firrtl.circuit "B" attributes {annotations = [{class = "a"}, {class = "b", target = "~B|B"}]} {
    firrtl.module @B() {}
  }
}
