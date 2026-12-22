import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

/**
 * Merge Tailwind CSS classes cleanly with conditional support.
 */
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export const LUXURY_EASE = [0.22, 1, 0.36, 1] as const;

export const SPRING_TACTILE = {
  type: 'spring' as const,
  stiffness: 360,
  damping: 32,
  mass: 0.9,
};
