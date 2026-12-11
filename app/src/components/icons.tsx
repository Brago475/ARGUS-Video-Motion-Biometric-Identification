type Props = { size?: number }

const line = (size = 18) => ({
  width: size,
  height: size,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.8,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
})

export const UploadIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M12 15V4M7.5 8.5 12 4l4.5 4.5M4 19h16" /></svg>
)

export const DownloadIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M4 19h16" /></svg>
)

export const FolderIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" /></svg>
)

export const VideoIcon = ({ size }: Props) => (
  <svg {...line(size)}><rect x="2" y="6" width="14" height="12" rx="2" /><path d="M16 10l6-3v10l-6-3z" /></svg>
)

export const PlayIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M7 5v14l12-7z" fill="currentColor" stroke="none" /></svg>
)

export const PauseIcon = ({ size }: Props) => (
  <svg {...line(size)}>
    <rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none" />
    <rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none" />
  </svg>
)

export const PlayOutlineIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M7 5v14l12-7z" /></svg>
)

export const VolumeIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M4 9v6h4l5 4V5L8 9zM16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12" /></svg>
)

export const MuteIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M4 9v6h4l5 4V5L8 9zM17 9l5 6M22 9l-5 6" /></svg>
)

export const FullscreenIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" /></svg>
)

export const ImageIcon = ({ size }: Props) => (
  <svg {...line(size)}><rect x="3" y="5" width="18" height="14" rx="2" /><circle cx="9" cy="10" r="1.5" /><path d="M21 16l-5-5-8 8" /></svg>
)

export const EyeIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z" /><circle cx="12" cy="12" r="3" /></svg>
)

export const CameraIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M4 8h3l2-3h6l2 3h3v11H4z" /><circle cx="12" cy="13" r="3.5" /></svg>
)

export const CropIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M6 2v14a2 2 0 0 0 2 2h14M2 6h14a2 2 0 0 1 2 2v14" /></svg>
)

export const LayersIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5" /></svg>
)

export const SparkleIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M12 3l2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.8-2.2z" /></svg>
)

export const SearchIcon = ({ size }: Props) => (
  <svg {...line(size)}><circle cx="11" cy="11" r="6" /><path d="M20 20l-4.5-4.5" /></svg>
)

export const UsersIcon = ({ size }: Props) => (
  <svg {...line(size)}><circle cx="9" cy="8" r="3.5" /><path d="M3 20a6 6 0 0 1 12 0M16 4.5a3.5 3.5 0 0 1 0 7M18 14a6 6 0 0 1 3 6" /></svg>
)

export const UserIcon = ({ size }: Props) => (
  <svg {...line(size)}><circle cx="12" cy="8" r="4" /><path d="M4 21a8 8 0 0 1 16 0" /></svg>
)

export const SwapIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M4 8h14l-3-3M20 16H6l3 3" /></svg>
)

export const SendIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M4 12 20 4l-6 16-3-7z" /></svg>
)

export const CloseIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M6 6l12 12M18 6 6 18" /></svg>
)

export const ChartIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M4 20V11M10 20V5M16 20v-7M2 20h20" /></svg>
)

export const FileIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M6 3h9l4 4v14H6zM15 3v4h4M9 12h6M9 16h6" /></svg>
)

export const CheckIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M5 12.5l4.5 4.5L19 7" /></svg>
)

export const ClockIcon = ({ size }: Props) => (
  <svg {...line(size)}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>
)

export const ChevronIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M9 6l6 6-6 6" /></svg>
)

export const StarIcon = ({ size }: Props) => (
  <svg {...line(size)}>
    <path d="M12 3l2.6 5.6 6.1.7-4.5 4.2 1.2 6L12 16.6 6.6 19.5l1.2-6L3.3 9.3l6.1-.7z" fill="currentColor" stroke="none" />
  </svg>
)

export const InfoIcon = ({ size }: Props) => (
  <svg {...line(size)}><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></svg>
)

export const DetachIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M14 4h6v6M20 4l-8 8M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4" /></svg>
)

export const ShrinkIcon = ({ size }: Props) => (
  <svg {...line(size)}><path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5" /></svg>
)

export const DockIcon = ({ size }: Props) => (
  <svg {...line(size)}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M15 4v16M7 12h5M10 9.5l2.5 2.5-2.5 2.5" /></svg>
)