// RUN: circt-opt %s --allow-unregistered-dialect --split-input-file --pass-pipeline='builtin.module(test-inner-ref-users)' -o /dev/null 2>&1 | FileCheck %s
// RUN: circt-opt %s --allow-unregistered-dialect --split-input-file --pass-pipeline='builtin.module(test-inner-ref-users{walk-types=false})' -o /dev/null 2>&1 | FileCheck %s --check-prefix=NOTYPES

// Holders: the namespace's own attributes, hierpaths, sv.verbatim and sv.bind
// (InnerRefUserOpInterface or symbol user verifiers), sv.macro.def (neither),
// and a result type.

// CHECK:      inner refs: 5, users: 8
// CHECK-NEXT: #hw.innerNameRef<@A::@w> -> hw.wire
// CHECK-NEXT:   builtin.module
// CHECK-NEXT:   hw.hierpath @nla
// CHECK-NEXT:   sv.verbatim
// CHECK-NEXT: #hw.innerNameRef<@A::@p> -> port 0
// CHECK-NEXT:   hw.hierpath @nlaPort
// CHECK-NEXT: #hw.innerNameRef<@A::@f> -> hw.wire field 1
// CHECK-NEXT:   sv.macro.def
// CHECK-NEXT:   test.typed
// CHECK-NEXT: #hw.innerNameRef<@Top::@inst> -> hw.instance
// CHECK-NEXT:   hw.hierpath @nla
// CHECK-NEXT:   hw.hierpath @nlaPort
// CHECK-NEXT:   sv.bind
// CHECK-NEXT: #hw.innerNameRef<@Top::@gone> -> dangling
// CHECK-NEXT:   sv.verbatim
// CHECK-NOT:  #hw.innerNameRef

// Without types, the type-only holder disappears.
// NOTYPES:      inner refs: 5, users: 7
// NOTYPES:      #hw.innerNameRef<@A::@f> -> hw.wire field 1
// NOTYPES-NEXT:   sv.macro.def
// NOTYPES-NEXT: #hw.innerNameRef<@Top::@inst>
module attributes {test.root = #hw.innerNameRef<@A::@w>} {
  hw.hierpath @nla [@Top::@inst, @A::@w]
  hw.hierpath @nlaPort [@Top::@inst, @A::@p]
  sv.macro.decl @M
  sv.macro.def @M "{{0}}" ([#hw.innerNameRef<@A::@f>])
  hw.module @A(in %in: i1 {hw.exportPort = #hw<innerSym@p>}) {
    %w = hw.wire %in sym @w : i1
    %c = hw.struct_create (%in, %in) : !hw.struct<a: i1, b: i1>
    %s = hw.wire %c sym [<@f,1,public>] : !hw.struct<a: i1, b: i1>
    sv.verbatim "{{0}}" {symbols = [#hw.innerNameRef<@A::@w>]}
    %t = "test.typed"() : () -> tensor<1xi1, #hw.innerNameRef<@A::@f>>
    hw.output
  }
  hw.module @Top(in %in: i1) {
    hw.instance "inst" sym @inst @A(in: %in: i1) -> () {doNotPrint}
    sv.verbatim "{{0}}" {symbols = [#hw.innerNameRef<@Top::@gone>]}
  }
  sv.bind <@Top::@inst>
}

// -----

// Kanagawa carries inner references in types.  A value's type belongs to its
// defining op: the instance is a user through its attribute and its result
// type, and the get_port that consumes the value is not a user.

// CHECK:      inner refs: 1, users: 1
// CHECK-NEXT: #hw.innerNameRef<@D::@Child> -> kanagawa.container
// CHECK-NEXT:   kanagawa.container.instance
// CHECK-NOT:  #hw.innerNameRef
// NOTYPES:      inner refs: 1, users: 1
kanagawa.design @D {
  kanagawa.container sym @Parent {
    %i = kanagawa.container.instance @child, <@D::@Child>
    %p = kanagawa.get_port %i, @in : !kanagawa.scoperef<@D::@Child> -> !kanagawa.portref<in i32>
  }
  kanagawa.container sym @Child {
    %in = kanagawa.port.input "in" sym @in : i32
  }
}

// -----

// An OM reference nests the inner reference inside another attribute, and
// om.constant does not implement InnerRefUserOpInterface.

// CHECK:      inner refs: 1, users: 1
// CHECK-NEXT: #hw.innerNameRef<@A::@w> -> hw.wire
// CHECK-NEXT:   om.constant
// NOTYPES:    inner refs: 1, users: 1
hw.module @A(in %in: i1) {
  %w = hw.wire %in sym @w : i1
}
om.class @C() -> (r: !om.ref) {
  %0 = om.constant #om.ref<#hw.innerNameRef<@A::@w>> : !om.ref
  om.class.fields %0 : !om.ref
}
