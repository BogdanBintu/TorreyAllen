
General
-------

The Steve software is used for generating image mosaics and determining how
your sample is laid out on a coverslip. The various settings such as which
objectives are available, which objective is the current objective, camera
orientation and pixel size are contained in the mosaic settings section of
the HAL parameters default file. If HAL is running then Steve will query HAL
to get this information. If HAL is not running then Steve will look for this
information in the .xml file associated with the movies that are saved by HAL.

"File" -> "Save Positions" will create a list of positions that you can use
with the Dave program.

The scroll wheel on the mouse can be used to zoom in or out of either the
Mosaic or Sections view.

Right clicking on the Mosaic window or the Sections window will bring up a
menu of options. In addition there are a number of "secret" keys:

 Mosaic tab in front:
  1. After clicking in the view area:
    <space> - Take a picture at the current mouse position.
    <3> - Take a 3x3 grid of pictures around the current mouse
       position.
    <5> - Take a 5x5 grid of pictures.
    <7> - Take a 7x7 grid of pictures.
    <9> - Take a 9x9 grid of pictures.
    <g> - Take a X x Y grid of pictures.
    <p> - Add the current mouse position to the list of 
       positions.
    <s> - Add the current mouse position to the list of
       sections.
  2. After clicking in the positions box:
    <a,w,s,d> - Change the position of the highlighted section.

 Sections tab in front:
  1. After clicking in the view area:
    <space,1> - Take an images at each section center.
    <3> - Take a 3x3 grid of pictures at each section
     center.
    <5> - Take a 5x5 grid of pictures.
    <g> - Take a X x Y grid of pictures.
    <u> - Force an update of the view.
  2. After clicking in the sections box:
    <arrow key> - Change cell.
    <w,s> - Increment / decrement cell value.


Make Mask: position ordering
----------------------------

On completion of a Make Mask session, Steve generates the same acquisition
grid in calibrated stage microns as before. Each mask is reordered using
Moore (closed space-filling) curves on the grid, followed by penalized
2-opt and 3-opt refinement. A long move of length d has cost
d + 4 * max(0, d - h)^2 / h, where h is the larger calibrated grid step.
This discourages large moves without discarding any selected FOV.
Up to three distinct Moore seeds are refined, using spatial nearest
neighbors and a bounded number of passes. There is no 250-FOV cutoff or
serpentine fallback. The heuristic is not a guaranteed globally optimal
tour or a hard maximum-distance constraint, especially for disconnected
masks. No full bounding-grid or dense pairwise-distance matrix is allocated.

The resulting cycle is opened at the field nearest the existing start
coordinate; the previous intentional repeat of the first two fields is
preserved. pos_*.txt and newly added Steve positions use the same order.
The status bar reports "Moore + penalized 3-opt" after completion.
For large masks, graphics and position-list entries are appended in a
batch, with the scene bounding rectangle calculated once per mask.
The Steve console reports separate selection, routing, file-write and
GUI insertion durations so a slow phase can be identified.
After the mask editor closes, Steve prompts for the number of position
sets. The default 1 preserves the existing per-mask files. For k > 1,
all optimized mask routes are concatenated in their existing order and
split into k consecutive nonempty chunks with sizes differing by at most
one. The existing coordinates and repeated fields are preserved; no extra
closing fields are added at chunk boundaries. Cancel skips the export.
Only the files being generated are overwritten; older pos_*.txt files
outside the current output set are not deleted.

Adding Modules
--------------

1. Add a tab to steve (qtdesigner.ui) for your module.

2. Add module (subclass of steveModule.SteveModule) to initialization section
   of steve (steve.py).

3. Access items in the graphics scene with self.item_store
   (see steveItems.py).

4. Talk to HAL with self.comm (see comm.py).

5. Take images with HAL with self.image_capture (see imageCapture.py and
   mosaic.py for an example). You can also modify how images are acqired
   and displayed using ImageCapture.setMovieLoaderTaker().
