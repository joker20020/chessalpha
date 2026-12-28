<script setup lang="ts">
defineProps<{ piece: string; white: boolean }>()
</script>

<template>
  <g class="chess-piece" :class="{ ivory: white }" stroke-linecap="round" stroke-linejoin="round">
    <ellipse cy="25" rx="24" ry="3.5" stroke="none" fill="#0a262b" opacity=".16" />
    <g v-if="piece === 'p'">
      <path d="M-16 16C-16 10-9 10-7 1L-9 -1L-6 -5A10 10 0 1 1 6 -5L9 -1L7 1C9 10 16 10 16 16Z" />
      <path d="M-7 0H7" class="detail" />
    </g>
    <g v-else-if="piece === 'r'">
      <path d="M-20 -24H-11V-17H-5V-24H5V-17H11V-24H20V-10L14 -5V8L18 15H-18L-14 8V-5L-20 -10Z" />
      <path d="M-18 -10H18M-13 -5H13M-13 8H13" class="detail" />
    </g>
    <g v-else-if="piece === 'n'">
      <path d="M-17 16C-16 6-6 4-5 -6L-13 -1Q-18 3-23 -3L-24 -7L-14 -21L-13 -29L-6 -24Q6 -29 15 -16C21 -7 20 8 20 16Z" />
      <path d="M-4 -20C8 -17 13 -3 13 10M-21 -5L-19 -6" class="detail" />
      <circle cx="-11" cy="-14" r="2.2" class="inlay" />
    </g>
    <g v-else-if="piece === 'b'">
      <path d="M-17 16Q-7 8-10 2C-23 -10-8 -19 0 -25C8 -19 23 -10 10 2Q7 8 17 16Z" />
      <circle cy="-25" r="4" />
      <path d="M-4 -14L4 -6M-11 1H11M-9 6H9" class="detail" />
    </g>
    <g v-else-if="piece === 'q'">
      <path d="M-16 15L-15 5L-24 -15L-10 -3L-12 -22L-4 -5L0 -26L4 -5L12 -22L10 -3L24 -15L15 5L16 15Z" />
      <circle v-for="i in 5" :key="i" :cx="(i-3)*12" :cy="[-16,-22,-26,-22,-16][i-1]" r="3.5" />
      <path d="M-14 5Q0 1 14 5M-14 10Q0 6 14 10" class="detail" />
    </g>
    <g v-else>
      <path d="M-2 -28H2V-24H7V-20H2V-13H-2V-20H-7V-24H-2Z" />
      <path d="M-16 16L-17 5C-34 -7-19 -22-6 -13L0 -17L6 -13C19 -22 34 -7 17 5L16 16Z" />
      <path d="M0 -12V-1M-16 5Q0 0 16 5M-15 10Q0 6 15 10" class="detail" />
    </g>
    <path :d="piece === 'p' ? 'M-19 24V20Q-18 15-13 15H13Q18 15 19 20V24Z' : 'M-23 24V20L-18 14H18L23 20V24Z'" />
    <path :d="piece === 'p' ? 'M-15 19H15' : 'M-19 20H19'" class="detail" />
  </g>
</template>

<style scoped>
.chess-piece {
  --inlay: #c2d7d8;
  stroke: #102832;
  stroke-width: 2.2;
  fill: #223c46;
}
.ivory {
  --inlay: #1e3840;
  fill: #fff;
}
.detail {
  fill: none;
  stroke-width: 1.9;
  stroke: var(--inlay);
}
.inlay {
  stroke: none;
  fill: var(--inlay);
}
</style>
