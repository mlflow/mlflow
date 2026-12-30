/**
 * SVG artifacts are shown from a `data:` URL rather than a blob URL. `<img>` needs an
 * `image/svg+xml` type to render SVG, and a blob URL of that type opened directly (e.g. "Open
 * image in new tab") is a document in the MLflow origin that runs the SVG's script. A `data:`
 * URL document gets an opaque origin instead.
 */
export const readSvgAsDataUrl = (svg: BlobPart) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(new Blob([svg], { type: 'image/svg+xml' }));
  });
