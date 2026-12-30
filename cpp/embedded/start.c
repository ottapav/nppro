/* What a program needs to start on a bare Cortex-M: the vectors, and the floating-point unit on.
   The rest is newlib with semihosting (rdimon): files, printf and exit are those of the host. */
#include <stdint.h>

extern uint32_t __stack;
extern void _start(void);

void reset(void) {
  *(volatile uint32_t*)0xE000ED88 |= 0xFU << 20; /* CPACR: access to the FPU */
  __asm volatile("dsb\n isb");
  _start();
}

static void fault(void) {
  /* semihosting: exit with an error */
  __asm volatile("movs r0, #0x18\n movw r1, #0x0023\n movt r1, #0x0002\n bkpt #0xAB");
  for (;;) {
  }
}

__attribute__((section(".vectors"), used)) static void* const vectors[16] = {
    &__stack, (void*)reset, (void*)fault, (void*)fault, (void*)fault, (void*)fault, (void*)fault,
};
