ENTRY(_start)

MEMORY
{
    ROM (rx)  : ORIGIN = 0x00010000, LENGTH = 256K
    RAM (rwx) : ORIGIN = 0x00100000, LENGTH = 512K
}

PHDRS
{
    text   PT_LOAD FLAGS(5); /* R | X */
    rodata PT_LOAD FLAGS(4); /* R */
    data   PT_LOAD FLAGS(6); /* R | W */
}

SECTIONS
{
    .text : ALIGN(4)
    {
        *(.text.start .text.start.*)
        *(.text .text.*)
        . = ALIGN(4);
    } > ROM :text

    .rodata : ALIGN(4)
    {
        *(.rodata .rodata.* .srodata .srodata.*)
        . = ALIGN(4);
    } > RAM :rodata

    .data : ALIGN(4)
    {
        *(.data .data.* .sdata .sdata.*)
        . = ALIGN(4);
    } > RAM :data

    .bss : ALIGN(4)
    {
        *(.bss .bss.* .sbss .sbss.*)
        *(COMMON)
        . = ALIGN(4);
    } > RAM :data

    /DISCARD/ :
    {
        *(.eh_frame .eh_frame.*)
        *(.comment)
        *(.riscv.attributes)
        *(.note .note.*)
    }
}
