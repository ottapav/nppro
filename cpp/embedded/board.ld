/* The boards mps2-an386 (Cortex-M4) and mps2-an500 (Cortex-M7) of qemu: 4 MB for the code, 4 MB for
   the data. */
MEMORY {
  CODE (rx) : ORIGIN = 0x00000000, LENGTH = 4M
  RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 4M
}
ENTRY(reset)
SECTIONS {
  .text : {
    KEEP(*(.vectors))
    *(.text* .rodata*)
    KEEP(*(.init)) KEEP(*(.fini))
    . = ALIGN(4);
    __preinit_array_start = .; KEEP(*(.preinit_array*)) __preinit_array_end = .;
    __init_array_start = .; KEEP(*(SORT(.init_array.*) .init_array)) __init_array_end = .;
    __fini_array_start = .; KEEP(*(SORT(.fini_array.*) .fini_array)) __fini_array_end = .;
  } > CODE
  .ARM.extab : { *(.ARM.extab*) } > CODE
  .ARM.exidx : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > CODE
  .data : { *(.data*) } > RAM   /* qemu loads it here: nothing to copy */
  .bss (NOLOAD) : { __bss_start__ = .; *(.bss* COMMON) . = ALIGN(8); __bss_end__ = .; } > RAM
  end = .; __end__ = .;  /* the heap of newlib: tests and examples use it, the library does not */
  __stack = ORIGIN(RAM) + LENGTH(RAM);
}
