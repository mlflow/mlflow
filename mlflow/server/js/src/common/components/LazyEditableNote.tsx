import React from 'react';
import type { ComponentProps } from 'react';
import { ParagraphSkeleton } from '@databricks/design-system';
import { SectionErrorBoundary } from './error-boundaries/SectionErrorBoundary';
import type { EditableNote as EditableNoteComponent } from './EditableNote';

export type EditableNoteProps = ComponentProps<typeof EditableNoteComponent>;

// The note pulls in the Markdown converter and sanitizer, which an empty description never renders.
const EditableNote = React.lazy(() => import('./EditableNote').then((module) => ({ default: module.EditableNote })));

export const LazyEditableNote = (props: EditableNoteProps) => (
  <SectionErrorBoundary>
    <React.Suspense fallback={<ParagraphSkeleton />}>
      <EditableNote {...props} />
    </React.Suspense>
  </SectionErrorBoundary>
);
