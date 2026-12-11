export function Logo({ size = 26 }: { size?: number }) {
  // a brain outline split by the mid-sagittal plane, with a lesion on one side: what the tool compares
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <path d="M16 4c-5.5 0-10 4.4-10 10.6S10.5 28 16 28s10-7.2 10-13.4S21.5 4 16 4z" fill="none" stroke="currentColor" strokeWidth="2" />
      <line x1="16" y1="4" x2="16" y2="28" stroke="currentColor" strokeWidth="1.4" strokeDasharray="2 2" />
      <circle cx="20.6" cy="13.5" r="3" fill="#ff5a36" />
      <circle cx="11.4" cy="13.5" r="3" fill="none" stroke="currentColor" strokeWidth="1.2" strokeDasharray="1.5 1.5" />
    </svg>
  )
}
