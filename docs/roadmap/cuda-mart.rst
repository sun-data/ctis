CPU and CUDA MART Roadmap
=========================

*As of 2026-12-17.*

Every numerical piece of a fast MART now exists,
and ``regridding.Regridder`` joins most of them:
one sparse CSR operator with both of its transposes,
assembled and applied on the host or on a GPU.
:class:`~ctis.inverters.MartInverter` now runs on it on the host,
for an :class:`~ctis.instruments.IdealInstrument`
and for an :class:`~ctis.instruments.OptikaInstrument`,
the model of an optical system and its sensor,
with the spectral lines of a scene kept apart,
on matrices assembled one wavelength at a time,
so that the weights of the whole scene are never held at once.
An instrument can also leave pixels of its sensor out of its model, and so out of the fit,
as tempest left out the shadow of the storage mask on each sensor of ESIS.
All seven spectral lines of ESIS now fit on the host at production:
their matrices are built in 7.4 to 7.9 minutes, with a peak of 58 GB.
What remains is the same loop on a GPU and, for the ESIS Level-4 product,
the tied model of ESIS, which today lives in scripts.
The host comes first.
The production grid of ESIS needs about 48.5 GB,
which an 80 GB GPU holds and the 24 GB one of the workstation does not,
but which fits well within the 128 GB of its host,
so the host is where the product can be made and checked today.
The charge diffusion of the sensor is applied beside the matrix on the host,
from optika 4.0, which ctis needs from then on.
The same matrices can also be exported, for collaborators whose codes are not ctis,
as :mod:`scipy` arrays in an HDF5 file,
with the blur of the sensor folded into them;
see :doc:`../formats/instrument-matrices`.

Frame 15 of the flight has now been inverted on the host at production,
with the spectral lines of the model of tempest untied, in 11 minutes.
It showed what M8 must take from tempest besides the tied lines,
and, on synthetic frames whose O V moves as the quiet Sun seen by SUMER,
how much of a Doppler shift MART recovers:
a third to a half of it over 3″, and a fifth to a third over 12″;
see `Frame 15 on the host`_.

Frame 15 was then inverted again with every line of the passband,
in a coarse pass which also fits the gains of the channels, their vignetting
and the light which the model lacks.
It settled most of what the product of M8 needs beyond tempest,
left one smooth light as a fitted term whose cause is open,
and left light spread from the images themselves undecided;
see `The coarse pass of frame 15`_.
M8 is now a port of tempest, which the gates hold to,
followed by the product, which carries over what frame 15 taught;
see `Milestones`_.

Where things stand
------------------

.. list-table::
    :header-rows: 1
    :widths: 22 22 18 38

    * - Piece
      - Where
      - Status
      - What it gives a fast MART
    * - Device weights, ``regridding.weights(device="cuda")``
      - regridding
      - Released
      - Conservative weights built on the GPU;
        the output grid must be a uniform, axis-aligned lattice
    * - ``regridding.convolve_weights()`` on the device
      - regridding 3.5.0
      - Released
      - A PSF folded into the weights without leaving the GPU
    * - ``regridding.regrid_from_weights()`` on the device
      - regridding
      - Released
      - Applies device weights, one kernel launch per orthogonal element;
        rejects ``torch`` tensors
    * - ``regridding.transpose_weights_conservative()`` on the device
      - `regridding #69 <https://github.com/sun-data/regridding/pull/69>`__
      - Released in 3.5.1 on 2026-10-08
      - Conservative transposes of device weights;
        its per-grid cell volumes give the CSR operator its conservative scaling
    * - ``regridding.Regridder``
      - `regridding #70 <https://github.com/sun-data/regridding/pull/70>`__
      - Released in 3.7.0 on 2026-11-13
      - Every channel and wavelength in one CSR matrix,
        with broadcasting declared by shapes, exact and conservative transposes,
        assembly on the host or GPU that agree bit for bit,
        and products in float32 where the matrix and the values both are
    * - ``regridding.RegridderBuilder``
      - `regridding #75 <https://github.com/sun-data/regridding/pull/75>`__
      - Released in 3.8.0 on 2026-11-23
      - The same operator and its conservative transpose,
        assembled from weights given a block at a time, in two passes,
        so that the weights are never held at once;
        bit for bit what ``Regridder.from_weights()``
        and ``Regridder.transpose_conservative()`` give, once exact zeros are dropped
    * - :class:`~ctis.inverters.MartInverter`
      - ctis 0.5.0
      - Released
      - The reference algorithm, on the host through :mod:`named_arrays`,
        with PSF support in :class:`~ctis.instruments.IdealInstrument`
    * - :class:`~ctis.inverters.MartInverter` on the ``Regridder``
      - `ctis #40 <https://github.com/sun-data/ctis/pull/40>`__
      - Released in 0.6.0 on 2026-11-16
      - The same algorithm on the host, on raw arrays and compiled code,
        for an :class:`~ctis.instruments.IdealInstrument`:
        frames solved together, float32 as an option,
        and the reference path kept for the instruments without matrices
    * - :class:`~ctis.instruments.OptikaInstrument` on the ``Regridder``
      - `ctis #41 <https://github.com/sun-data/ctis/pull/41>`__
      - Released in 0.6.0 on 2026-11-16
      - The model of an optical system and its sensor on the same matrices:
        the gain of each wavelength folded into them,
        one variance-to-mean ratio for each spectral line,
        and the lines of a scene along an axis the instrument names,
        ``axis_line``, which is ``axis_ion`` from 1.0.0
    * - Matrices assembled a wavelength at a time
      - `ctis #54 <https://github.com/sun-data/ctis/pull/54>`__
      - Released in 0.7.0 on 2026-12-03
      - The matrices of :class:`~ctis.instruments.IdealInstrument`
        and :class:`~ctis.instruments.OptikaInstrument`
        built with ``regridding.RegridderBuilder``,
        one wavelength of one spectral line at a time,
        which fits all seven lines of ESIS at production on the host
    * - Pixels left out of the model, ``where_sensor``
      - `ctis #56 <https://github.com/sun-data/ctis/pull/56>`__
      - Released in 0.7.0 on 2026-12-03
      - The pixels of its sensor which an instrument models,
        for :class:`~ctis.instruments.IdealInstrument`
        and :class:`~ctis.instruments.OptikaInstrument`:
        elsewhere the images are zero, the backprojection takes nothing,
        and MART leaves the pixels out of its merit,
        on the matrices and on the reference path alike
    * - Matrices for other codes, ``matrices()``
      - `ctis #59 <https://github.com/sun-data/ctis/pull/59>`__
      - Released in 0.8.0 on 2026-12-10
      - Nothing to the loop itself:
        the matrices it iterates on, with the factors around them folded in,
        as :mod:`scipy` arrays with the noise model and the grids of the instrument,
        saved to an HDF5 file which codes without ctis can read.
        Read from the operators, so it follows every milestone which changes them
    * - Ions which emit several lines, ``axis_ion``
      - `ctis #57 <https://github.com/sun-data/ctis/pull/57>`__
      - Released in 1.0.0 on 2026-12-17
      - The scene of each ion on a grid of velocities,
        imaged by each of its lines at its own rest wavelength
        with a fixed photon ratio, as tempest ties O IV and Mg X,
        for :class:`~ctis.instruments.IdealInstrument`
        and :class:`~ctis.instruments.OptikaInstrument`:
        each line keeps its own gain and variance-to-mean ratio,
        and the backprojection of an ion blends those of its lines as tempest does.
        The matrices for other codes refuse an instrument whose ions emit lines of their own,
        which their format has no place for yet
    * - ``torch`` ``Regridder``
      - ctis ``feature/parametric-inverter``, ``feature/elastic-net-inverter``
      - Unmerged
      - Weights as one CSR matrix with an explicit transpose;
        its CUDA product is that of ``torch``, which does not repeat exactly on long rows;
        the ``Regridder`` of regridding generalizes it
    * - Device weights in optika, ``LinearSystem.weights(device="cuda")``
      - `optika #229 <https://github.com/sun-data/optika/pull/229>`__
      - Released in 3.1.0
      - The weights of an optical model built on the GPU;
        its distortion, vignetting and effective area are still prepared on the host
    * - Compiled polynomials, ``na.PolynomialFitFunctionArray``
      - `named-arrays #279 <https://github.com/sun-data/named-arrays/pull/279>`__
      - Released in 2.20.0 on 2026-11-12
      - That preparation in 3.3 s per spectral line of ESIS at production,
        instead of 28.1 s
    * - Sensor kernels, with charge diffusion
      - `optika #255 <https://github.com/sun-data/optika/pull/255>`__, for optika 4.0
      - Released in 4.0.0 on 2026-12-30
      - The blur of the noise-free sensor as a kernel per wavelength,
        its exact and scaled transposes, and a variance kernel for the noise model
    * - Level-4 GPU MART scripts
      - esis ``wip/level4-tempest-tooling``
      - Unmerged scripts
      - The production run: 30 frames in about 10 minutes on one H100,
        from CPU-built weights;
        the only home of the tied model of ESIS
    * - Distortion fit of the flight model
      - `esis #91 <https://github.com/esis-mission/esis/pull/91>`__
      - Merged on 2026-11-23
      - The instrument a Level-4 model in the package is built from
    * - MART benchmarks
      - Local scripts
      - Throwaway
      - The MART loop of :class:`~ctis.inverters.MartInverter` on raw ``torch``
        tensors, with per-element device weights and with the CSR operator;
        both match the solution of ctis to 2e-14 of its peak
    * - First look at frame 15 of the flight
      - Local scripts
      - Throwaway
      - The untied model of ESIS inverted on the host at production,
        on frame 15 and on synthetic frames with known Doppler shifts;
        see `Frame 15 on the host`_
    * - Coarse pass of frame 15
      - Local scripts
      - Throwaway
      - Every line of the passband, the gains and vignetting of each channel,
        and the light which the model lacks, fitted on frame 15;
        see `The coarse pass of frame 15`_

What we learned
---------------

One CSR operator makes a MART iteration on the GPU 29 to 223 times faster than ctis,
and 3.9 to 8.5 times faster than the per-element GPU path,
by replacing 160 kernel launches with two.
On the host alone it is 2.1 to 8 times faster than ctis.

.. figure:: cuda-mart/iteration-times.png
    :width: 100%
    :alt: Milliseconds per MART iteration for three problems and four implementations, on a log scale.

    Milliseconds per MART iteration on an RTX 4090 and 48 host threads,
    for the tutorial, the PSF tutorial with 21 by 21 PSFs,
    and a 256 by 256 scene over 50 fixed iterations.
    All three ran back to back on 2026-10-12,
    with other applications keeping the GPU about 10% busy;
    each time is the best of 3 runs on the host and 5 on the GPU.
    Every implementation matched the solution of ctis to 2e-14 of its peak.

- **Launches dominate the GPU.**
  ``regrid_from_weights()`` launches one kernel per channel and wavelength,
  80 per regrid here, costing about 11 ms an iteration.
  The tempest scripts (one flat table per channel and ``index_add_``)
  and the ``torch`` ``Regridder`` (one CSR matrix) both avoid this.
- **Setup now dominates short runs.**
  On the PSF tutorial the CSR GPU path spends 2.7 s building its operators
  and 0.3 s iterating,
  so end to end it is 4.0 times faster than ctis,
  against 5.4 for the per-element path.
  Building the backprojection straight from the weights would remove
  one of its three assemblies and the transpose.
- **Short rows needed fewer threads.**
  The kernel gave every row a 32-thread warp,
  but without a PSF the rows of a backprojection hold about 3 entries each.
  It now gives each row as many threads as an average row has entries,
  rounded down to a power of two, up to a warp:
  2 for a backprojection without a PSF, that of ESIS included,
  and 32 for a forward operator or a backprojection with the 21 by 21 PSFs.
  At 256 by 256, the backprojection product went from 3.5 ms to under 0.5,
  against 0.6 to 0.7 for the sparse product of ``torch`` (cuSPARSE).
  Timed back to back, a MART iteration went from 6.1 ms to 2.8,
  against 2.7 for ``torch``;
  the gap left is about 0.2 ms of host time per product,
  which only small problems notice.
- **Assembly is cheap once parallel.**
  At 145M weights, assembling takes about 0.5 s on the GPU and on 48 host threads alike,
  and the transpose another 0.5 s.
  The host and GPU build the same matrix bit for bit.
- **Most of the host time of ctis is not regridding, except with large PSFs.**
  The same algorithm on raw arrays, with the same per-element regridding,
  takes 18 ms instead of 50 on the tutorial,
  and 247 instead of 628 on the 256 by 256 scene.
  The rest is :mod:`named_arrays` and :mod:`astropy` overhead:
  units, uncertain arrays, the residual correlation.
  On the PSF tutorial, where regridding 148M weights dominates,
  it takes 184 ms instead of 199.
- **At production scale the update must be compiled on the host.**
  At the size of the ESIS production grid,
  155M scene cells and four channels in float32,
  the update as ctis writes it in :mod:`numpy` takes 10.5 s an iteration on one thread,
  and one compiled pass over the same arrays takes 0.22 s.
  The products take about 2.3 s,
  scaled from a synthetic operator 14 times smaller.
- **Frames solved together share the matrix.**
  The host products are bound by memory traffic, most of it the matrix,
  which a batch of frames reads once.
  Four frames at once went through the forward product 2.1 times faster per frame,
  and through the backprojection 2.3 times.
- **The noise of the sensor changes between spectral lines, hardly within one.**
  In the model of the flight 1 sensor of ESIS in optika 3.9.0, an e2v CCD97 at -55 °C,
  an absorbed photon gives 3.75 electrons at He I 584 Å and 2.99 at O V 630 Å,
  and the variance-to-mean ratio of the signal falls from 2.34 to 2.04:
  25% and 14% across the lines of Level-4.
  Across ±200 km/s around one line they change by under 0.4% and by 0.2%.
  A forward product which keeps the lines apart
  can therefore give the variance from one ratio for each line.
  On the tutorial and the PSF tutorial, with their 20 wavelengths split into five lines
  of different yields, it gave the image and the variance of the reference path
  to 3e-15 of their peaks.
  Against an iteration with one yield, on the host,
  it took 1 to 3% longer on the PSF tutorial, 12 to 16% on the 256 by 256 scene,
  and about a quarter on the tutorial, as much as a second product does there.
  A second product, which a ratio for each wavelength needs,
  took from a quarter longer on the tutorial
  to between a half and two thirds longer on the PSF tutorial.
- **The flight model of ESIS runs on the matrices.**
  With two spectral lines, Mg X 625 Å and O V 630 Å,
  on a grid coarse enough for the reference path, 6″ cells and 6 velocity bins,
  the matrices of :class:`~ctis.instruments.OptikaInstrument` gave the images
  and the backprojection of its own methods to 2e-14 of their peaks,
  and after four iterations of MART the solution of the reference path,
  to 1.6e-14 of its peak in float64 and 1.5e-7 in float32.
  Their variance was within 6e-4 of that of the reference.
  With one ratio for both lines it would have been off by 5e-3:
  the two lines are 5 Å apart, and their ratios already differ by 1%.
  The four iterations took 1.0 s on the matrices and 17.7 s on the reference path.
- **At production, a spectral line of ESIS costs about a second an iteration on the host.**
  On the matrices of :class:`~ctis.instruments.OptikaInstrument` in float32,
  one line of the flight model, 483 million weights,
  took 1.0 s an iteration for one frame and 2.5 s for four frames at once,
  and two lines, 992 million weights, took 1.9 s for one frame.
  The matrices of one line were built in 34 s and take 12.3 GB,
  and those of two in 79 s and 24.8 GB, with a peak of 38.4 GB.
  A third of those weights are exact zeros, which the field stop leaves behind
  and the streamed build of M6 drops.
- **All seven lines of ESIS fit at production, assembled a wavelength at a time.**
  Built one wavelength of one spectral line at a time,
  both matrices of the seven lines of the flight model,
  2.13 billion entries each once the exact zeros are dropped,
  took 7.4 to 7.9 minutes, the weights included, with a peak of 58 GB,
  and take 41.6 GB in float32.
  An iteration of MART took 5.4 to 6.1 s for one frame.
  A block for each line was as fast and peaked as high,
  since the peak comes as the backprojection is transposed, not while a block is held,
  but a scene of one band is then one block:
  the PSF tutorial took 6.8 GB with it,
  against 5.6 GB on the matrices assembled at once and 5.1 GB a wavelength at a time.
- **A frame of the flight takes 11 minutes on the host.**
  Frame 15, with the seven lines of the model of tempest untied,
  on the flight model of esis #91 at 0.75″ and 24 velocity bins in float32,
  took 11.2 minutes with a peak of 59 GB:
  68 s to fit the distortion, 10 s to linearize the optics,
  7.1 minutes for both matrices,
  and 18 iterations of 4.0 s for each of its two inversions,
  one of the images as they came and one with each channel rescaled to the model.
  Over the twelve runs of the first look,
  building the matrices took 6.6 to 7.7 minutes, and the runs peaked at 59 to 63 GB.
  See `Frame 15 on the host`_.
- **Building the weights was the expensive step at production scale.**
  Tempest needed about 1.3 TB of cached CPU weights and 1.2 TB jobs per frame.
  Built on the GPU, the 148M weights of the PSF tutorial and their transpose
  take 0.95 s instead of 2.7 s.
  On the host, the weights of one spectral line of ESIS at production
  now take 18.5 s and need no cache;
  see `Regenerate or cache`_.
- **The scaling of the backprojection cancels in MART.**
  The adjoint of the ``torch`` ``Regridder`` is the exact transpose,
  and the backprojection of ctis is the conservative one:
  the exact transpose with each entry scaled by an input-cell factor
  over an output-cell volume, so both share one set of indices.
  MART divides the backprojection of the observed images by that of the predicted ones,
  so on a uniform pixel grid a factor on each scene cell cancels.
  With the exact transpose in place of the conservative one,
  the corrections agreed to 7e-16
  where the two backprojections differed by factors of 0.4 to 10.
  The scaling matters only to the first guess, which ctis takes from the backprojection,
  and to spectral lines tied in one window,
  where it sets how the lines are weighted against each other.
- **Atomic adds are not deterministic.**
  The device scatter adds in no fixed order,
  and the ratios of MART amplified that to 1e-10 where both sides are near zero.
  CSR gives identical results every run.
- **The sparse product of** ``torch`` **does not repeat exactly either.**
  On rows of 4,500 entries, all 100 repeated products differed,
  by 1 to 4 ulp in about half the values,
  even under ``torch.use_deterministic_algorithms(True)``.
  Short rows repeat, but the result for a column changes with the batch width.
  The kernel of the regridding ``Regridder`` repeats exactly in every case.
  The docstring of the ``torch`` ``Regridder`` in ctis calls its product
  bitwise deterministic on CUDA, which is wrong for long rows.
- **Precision and memory trade off.**
  Tempest stored values as float32 and indices as int32
  to fit the production grid on one 80 GB GPU.
  The benchmarks used float64 throughout to match ctis exactly.
  Measured, the CSR operator stores 12 bytes per weight per direction in float64
  and 8 in float32.
- **The GPU must be quiet to benchmark.**
  On the PSF tutorial the per-element path took 21 ms an iteration on a quiet GPU,
  27 ms with other applications keeping it about 10% busy,
  and 57 ms with video apps open.
  Single runs on a shared GPU varied by up to 30%,
  so the figure reports the best of several.
- **Stopping rules differ, and so do exponents and first guesses.**
  The PSF tutorial stops at the first :math:`\langle \chi^2 \rangle \leq 1`;
  tempest stops when :math:`\langle \chi^2 \rangle` improves by less than 1e-2;
  ctis stops when it improves by less than 1e-3.
  When these were timed, ctis raised each correction to
  :math:`\gamma = 2 / N` for :math:`N` channels unless told otherwise,
  where tempest uses :math:`\gamma = 1`, which is now the default of ctis too.
  ctis starts from a constant scene,
  and tempest from a Gaussian line profile inside the field stop,
  scaled to the observed images.

Design
------

The fast MART is :class:`~ctis.inverters.MartInverter` running on ``regridding.Regridder``:
two sparse CSR matrices, the forward model and a conservative transpose for the backprojection,
assembled where they are applied, on the host or on a GPU.
On a GPU the weights of regridding are built there too,
and only the merit, one number per channel, returns to the host each iteration,
until the solution does.

.. figure:: cuda-mart/design.png
    :width: 100%
    :alt: The CUDA MART in ctis: weights built once on the GPU, then a five-step loop.

    Build once, then a five-step loop, drawn here on a GPU.
    The host runs the same loop on arrays in its own memory.

The loop is the algorithm of ctis unchanged;
only the two products, the arrays it runs on and where they live differ.
Today's loop through :mod:`named_arrays` stays as the reference path,
which every gate compares against.

- **Operators as CSR, in regridding.**
  ``regridding.Regridder`` holds every channel and wavelength in one matrix,
  assembled from the weights of regridding where they were built:
  on a GPU, with the ``-1`` slots dropped and no round trip through the host.
  Each row sums in a fixed order,
  so the host and GPU build the same matrix bit for bit,
  and an iteration is two launches instead of 160.
  Each row is summed by as many GPU threads as an average row has entries,
  rounded down to a power of two, up to a warp,
  so the short rows of a backprojection no longer waste most of a warp.
- **Broadcasting declared by shapes.**
  The operator takes the shapes of the values going in and coming out.
  Where the weights vary along an axis,
  a length of 1 in the input means broadcast inside the matrix,
  and a length of 1 in the output means summed.
  Axes the weights lack are batch columns.
  The forward model is one product from (channel, wavelength, x, y) to (channel, x′, y′),
  on a scene for each channel:
  the scene times the photons that each of its units sends toward that channel,
  which one compiled pass writes.
  MART backprojects each channel on its own,
  so the backprojection is the conservative transpose of that same operator,
  derived the first time it is needed,
  and only one operator is assembled from the weights.
  An operator which shared the scene between the channels would save that pass,
  but its transpose would sum the channels,
  so the backprojection would need a second assembly.
- **Conservative values on the indices of the transpose.**
  The conservative transpose scales each entry of the exact one
  by an input-cell factor over an output-cell volume,
  taken from the element of the weights the entry came from.
  For the backprojection of MART, whose columns keep the channels apart,
  scaling the rows and columns would do the same;
  the ``Regridder`` scales each entry,
  so that the transpose of an operator sharing its input across channels is right too.
  Each entry is scaled once at build time.
  MART needs no exact values,
  so its backprojection stores only the conservative ones:
  4 bytes per entry in float32.
  A gradient inverter needs the exact values instead.
  Since the scaling cancels in the corrections of MART,
  the exact values would serve it as well wherever no lines are tied;
  the conservative ones are kept because the first guess of ctis is a backprojection too.
- **Inside** :class:`~ctis.inverters.MartInverter`\ **, on the host first.**
  The fast path runs the loop on raw arrays with the two products of the ``Regridder``,
  on the host or, behind a ``device`` option, on a GPU.
  The update rule and stopping tests stay those of the reference path.
  :mod:`named_arrays` stays at the boundaries:
  images in, a :class:`~named_arrays.FunctionArray` solution out.
  On the host the update is one compiled pass over the scene,
  since in :mod:`numpy` it would take more than four times as long as the products
  at production.
- **Frames in batches.**
  One pair of operators serves every frame of a flight,
  and the ``Regridder`` applies its matrix along a batch axis,
  so several frames are solved at once and share each pass over the matrix.
  Each frame stops at its own iteration, as it would alone,
  and a product does not depend on the width of its batch,
  so a batch gives the solutions the frames would have had one at a time.
  On the host, the production operators and the arrays of four frames take about 73 GB.
- **float64 by default, float32 as an option.**
  float64 matches the reference path to rounding.
  float32 cuts each stored weight from 12 to 8 bytes per direction,
  and the arrays of MART by half,
  which the ESIS production grid needs.
  Each row still sums in float64.
  A product is float32 only where the matrix and the values both are,
  so the arrays of MART at production take 8.1 GB instead of 16.2.
  Column indices are int32 whenever the matrix has fewer than :math:`2^{31}` columns.
- **The noise model of the instrument.**
  :class:`~ctis.instruments.IdealInstrument` gets shot plus read noise,
  as on the reference path.
  :class:`~ctis.instruments.OptikaInstrument` gets the model of its sensor
  in two steps.
  In M7 it is a gain for each channel and wavelength,
  and a variance-to-mean ratio for each channel and spectral line,
  both read from the sensor model of today instead of measured with a noise probe.
  The gain folds into the forward values, so the image is that of the reference path.
  The ratio changes by 14% across the lines of ESIS but by 0.2% within one,
  so one ratio serves a line, to about 0.1%.
  An instrument whose ratio strays from the middle of its range by more than 0.2%
  within a line provides no matrices, and is inverted on the reference path.
  So is one whose sensor does not respond to a wavelength,
  whose gain or ratio changes with the brightness of the light,
  which the instrument checks at one photon a second and at a thousand,
  or whose response differs from pixel to pixel,
  since the instrument asks the sensor for the response of one pixel.
  The forward matrix keeps the lines apart, as described below,
  and the variance of an image is the sum of the images of its lines,
  each times its ratio:
  one product gives the image and its variance.
  Tempest keeps a ratio for each wavelength,
  which needs a second product in every iteration.
  In M9, from optika 4.0, the sensor publishes kernels,
  and the variance of a line is its variance kernel convolved with its photon image.
  The variance kernel of optika 4.0 is the variance-to-mean ratio times the kernel,
  so the variance of a line is its blurred image times its ratio:
  still one product, and the one blur which the image needs.
  A variance kernel of another shape would take one more convolution for each line.
  The noise of neighboring pixels is correlated by the diffusion,
  which the variance of each pixel alone does not hold.
- **Streaming two-pass assembly at ESIS scale.**
  The production weights are 35 to 53 GB on the device,
  more than any GPU holds beside the matrix,
  and on the host they take at least as much memory again as the matrices they build.
  A builder takes them a block at a time, twice:
  the first pass counts the entries of each row, which fixes the size of the matrices,
  and the second places them.
  Both operators come from the one stream,
  since the conservative values of a block need its grids,
  which exist only while the block does.
  Exact zeros, which the field stop leaves behind, are dropped:
  a third of the weights of a spectral line at production.
  A block is every channel of one wavelength of one spectral line,
  which :mod:`optika` computes on its own,
  and the builder of regridding takes no offsets, scale or factor of its own:
  how the lines of an ion of ESIS take the scene of their ion,
  and how their backprojections are weighted against each other,
  are settled in ctis; see `Risks and open questions`_.
  The first pass cannot be skipped.
  The counting pass of the clipping kernel gives only an upper bound,
  1.5 to 1.8 times the entries kept,
  so exact sizes need the weights themselves.
- **Blurs on the pixel grid beside the matrix, at ESIS scale.**
  From optika 4.0, the noise-free model of a sensor includes charge diffusion:
  the expected image is the photon image convolved, per wavelength, with a small kernel.
  Folding that kernel into the weights, as ``convolve_weights()`` does for the PSF tutorial,
  would grow the 3.5 pixels each scene cell touches at production
  to about :math:`(\sqrt{3.5} + k - 1)^2` for a k by k kernel.
  With the slab model of the e2v CCD97 in optika #255,
  the 15 µm pixels of ESIS need 9 by 9 to hold all but 1e-6 of the charge
  (5 by 5 leaves out 5e-4),
  and the default kernel of the sensor is 11 by 11:
  28 to 40 times the entries.
  The forward matrix would grow from 17.7 GB to 490 to 710 GB in float32.
  Instead, the forward product is followed by the blur,
  and the backprojection starts with its transpose:
  two more launches an iteration, and no stored weights.
  The blur is a gather, each pixel summing its neighbors in a fixed order,
  so it repeats exactly like the products.
  The sensor supplies both of its transposes, as the ``Regridder`` does:
  the exact one for gradient inverters and the scaled one for MART.
  An optical PSF of ESIS, if one is added, goes the same way.
  On the host this is built.
  The instrument asks the sensor for the kernel of each wavelength,
  divides it by its sum, since the gain is already in the factor of each voxel,
  and blurs each spectral line with the mean of the kernels of its wavelengths.
  The scaled transpose is the correlation with the same kernel.
  For a line of one wavelength, the images, their variance and the backprojection
  are those of the per-wavelength model of :mod:`optika` to rounding.
  An instrument whose kernel moves more than 0.2% of the signal of a pixel
  within a line provides no matrices, as one whose variance-to-mean ratio strays does:
  the e2v CCD97 does over a band of visible light 40 nm wide, where it moves 1.1%,
  and across 0.2 nm in the extreme ultraviolet it moves under one part in a million.
  The pixels which the instrument does not model are left out after the blur,
  and before its transpose, so what the scene brings to them
  is still spread into the pixels around them, as it is on the sensor.
  A pixel which is left out because nothing lights it, as in the shadow of the storage mask,
  therefore still lends light to its neighbors in the model,
  about 15% of its own to the nearest column,
  which esis can avoid by leaving out a column or two beyond the shadow.
- **Pixels left out of the fit, around the matrices.**
  The mask over the storage region of each sensor of ESIS is slightly misaligned,
  and shades a strip of active columns at the short-wavelength edge of the sensor:
  about 8 to 22 of them, depending on the channel.
  The optical model knows nothing of the strip and predicts He I 584 Å there,
  so MART darkens the scene to match columns which were never lit.
  Tempest measured the strip from the images,
  and removed every weight which touches one of its pixels,
  or a pixel within 4 of the edge of a sensor,
  from the forward weights and from their transpose.
  In ctis an instrument names the pixels of its sensor which it models instead,
  with ``where_sensor``:
  a named array of booleans along the axes of the sensor
  and, if it differs between channels, those of the channels.
  The mask is applied around the matrices, not in them:
  the images and their variance are set to zero in the pixels it leaves out
  after the forward product,
  and so are the images before the backprojection.
  That takes the same terms out of every sum as removing the weights of those pixels would,
  but leaves the weights and their assembly as they are,
  so the streamed build of M6 needs no hook for it,
  and not a number in those pixels does no harm.
  A pixel left out has no variance,
  so MART leaves it out of :math:`\langle \chi^2 \rangle`,
  and out of the correlation of its residual.
  A mask which leaves out every pixel of a channel is refused,
  since MART would have nothing there to fit.
  Which pixels to leave out is the business of esis, as the tied lines are,
  so neither ctis nor regridding learns of the shadow.
- **Spectral lines on their own axis, at ESIS scale.**
  The noise of the sensor and, from optika 4.0, its diffusion kernel
  depend on wavelength, but the forward product sums over it.
  Both change from one line to the next and hardly within one.
  For the e2v CCD97 of optika #255 with 15 µm pixels,
  the gain falls by a quarter across 580 to 640 Å,
  but the shape of the kernel changes little:
  by up to 1.1e-4, 0.11% of a nearest-neighbor value,
  which moves 2.3e-4 of the charge,
  and within the ±210 km/s window of one line it moves under 3e-6.
  So the scene of ESIS keeps its lines along an axis of their own,
  which the instrument names with ``axis_ion``,
  and the forward matrix sums only within a line.
  Each line has its own wavelengths along the wavelength axis,
  the same number for every line.
  An image integrated over wavelength is summed over the lines too,
  and a backprojection is spread over the wavelengths of every line,
  so it conserves the total of the image as it does for one band.
  What depends on the line is applied to its image before the lines are summed:
  from M7 its variance-to-mean ratio, which gives the variance without a second product,
  and from M9 one kernel per channel and line, which blurs it.
  The shape rules of the ``Regridder`` need nothing new for this.
  The gain of each wavelength folds into the forward values,
  and its inverse into the conservative ones,
  so the image is that of the per-wavelength model of :mod:`optika` to rounding,
  and its variance to about 0.1%.
  At production this costs about 0.5 GB of row pointers and 0.25 GB of intermediate images.
- **Matrices for other codes, read from the same operators.**
  :meth:`~ctis.instruments.AbstractLinearInstrument.matrices` assembles nothing of its own:
  it reads the operators which MART iterates on,
  and rewrites them in the form a code without ctis can use,
  :class:`~ctis.instruments.InstrumentMatrices`, which it saves to an HDF5 file.
  So it follows every milestone which changes the operators,
  and its tests hold its images and backprojection to the reference path, as M5 and M7 are held.
  The form differs from that of the operators in four ways, each for the reader of the file.
  The forward matrix takes one scene, shared by the channels,
  so its transpose is the exact adjoint of the model, which gradient methods need.
  It sums the spectral lines into the images, each with its gain,
  so an image is one product;
  the variance then needs the columns of each line apart, a product for each line,
  where the operators need one.
  The pixels left out of the model are removed from both matrices,
  where the operators mask them around the matrices,
  so a file needs no mask, and holds the model of one choice of pixels.
  And the factors of the backprojection are folded into its values,
  so it gives the backprojection of the instrument in its own units,
  where the operators give it up to a factor which cancels in MART.
  The backprojection is still the conservative one; a file can leave it out.
  Two things it cannot follow on its own, a blur applied beside the matrix and the size of ESIS,
  are in `Risks and open questions`_.
- **Not chosen: a single-launch scatter, or a second matrix of transposed weights.**
  The scatter would remove the launch overhead but stay nondeterministic;
  CSR removes both.
  A second matrix would repeat the indices of the transpose,
  when only its values differ.
- **Not chosen: the sparse product of** ``torch`` **(cuSPARSE).**
  Its results do not repeat exactly on long rows,
  even in the deterministic mode of ``torch``,
  and change with the batch width.
  It cannot sum float32 entries in float64,
  and its 64-bit row pointers force 64-bit column indices,
  8.8 GB more per direction at ESIS scale.
  Our kernel now takes less time than it for the two products of MART together,
  from 17M weights up.

Milestones
----------

Nine milestones take the fast MART from prototype to the ESIS Level-4 product,
on the host first and then on a GPU.
M5 is the first one users can run, and its host half is done:
:class:`~ctis.inverters.MartInverter` runs on the ``Regridder`` on the host,
and the ``device`` option, for a GPU, remains.
The host halves of M7 and M6 are done too:
:class:`~ctis.instruments.OptikaInstrument` provides its matrices,
assembled one wavelength at a time,
which all seven spectral lines of ESIS at production fit.
M1 shipped in regridding 3.5.1, M3 in regridding 3.7.0, which M5 and M6 need,
and the builder of M6 in regridding 3.8.0.
M2 and M4 can start now, and the host needs neither.

.. figure:: cuda-mart/milestones.png
    :width: 100%
    :alt: Nine milestones and the ones each needs.

    Milestones M1 to M9, with the gate under the name.
    Arrows point from a milestone to the ones that need it.
    Each is one pull request, except M8, which is several.

The path of the host is M3, M5, M6, M7 and M8, of which M8 remains.
M4 only speeds up the build of the weights on a GPU,
so M5 needs it for its GPU gate alone.
M2 is off the path of MART, since the loop uses CSR products
rather than ``regrid_from_weights()``;
it fixes the ``torch`` bug the benchmark found.
The GPU transpose kernel of #69 is off the path too,
because the operator scales its own transpose,
but the cell-volume code of #69 is what that scaling uses.
M3 should be reviewed by the author of the ``torch`` ``Regridder``,
which it generalizes.
M6 builds the operators from blocks of weights produced on demand,
since the production weights fit beside the matrices on no GPU,
and on the host only barely.
Its host half builds all seven lines of ESIS in 7.4 to 7.9 minutes,
with a peak of 58 GB.
M7 no longer waits for optika 4.0.
It reads the gain of each wavelength and the noise of each spectral line
from the sensor model of today,
keeps the lines on their own axis,
and its gate is one that ctis can run by itself.
The comparison of frame 15 with tempest moves to M8,
since it needs the tied model of ESIS, which only M8 builds.
M8 is a port of the tempest scripts,
and with the tied model it brings the pixels which tempest left out of the fit,
the shadow of the storage mask on each sensor and a border of 4 pixels,
which esis measures and gives its instrument as ``where_sensor``.
It no longer waits for esis #70,
which holds the untied model on a base that esis #91 superseded,
while the distributed product used the tied one.
M9 is new: the charge diffusion of the sensor, which needs optika 4.0.
Its host half was brought forward, ahead of the esis half of M8,
and ctis needs optika 4.0 from then on,
so M8 reproduces the product of tempest on optika 4.0,
with the diffusion of the sensor turned off.

Frame 15, inverted on the host with its lines untied,
names more of what M8 must bring over from tempest:
the thermal widths of its first guess,
a normalization of each channel of each frame,
and its stopping rule.
It also names one thing M8 must change:
the support, which must not reach past the field stop of today's model.
See `Frame 15 on the host`_.

M8 is several pull requests, in two parts.
The first ports tempest, and is what the two gates of M8 hold to,
with the configuration of tempest:

1. ctis #57, the ions of a scene and the lines each emits, released in ctis 1.0.0.
2. In esis, the tied model of tempest in the package:
   the lines of O III and O IV with the ratios of the tied lines,
   the shadow of the storage mask on each sensor measured again,
   the distortion fit of esis #91, and a container for the Level-4 cube;
   then the run of both gates.

The second brings into the product what the coarse pass of frame 15 taught,
and reports each of its differences from tempest beside the results of the gates;
see `The coarse pass of frame 15`_:

3. In ctis, light added to the images of an instrument:
   a fixed image for each channel, such as the lines which a coarse pass subtracts,
   which counts in the noise as well as in the signal.
4. In ctis, a gain for each channel and line,
   and a smooth factor over the field of each channel,
   which a fit between inversions can set without assembling the matrices again.
5. In esis, the lines of the whole passband,
   the calibration of the flight fitted once with them,
   and the linear system of the coarse pass fixed so that it does not bend the vignetting.
6. In esis, the Level-4 run in two passes for the 30 frames, four at a time.

Pull requests 3 and 4 are new API in ctis, and are designed before they are built.

Validation and benchmarks
-------------------------

Every milestone is proven against the path it replaces,
on the host first and then on a GPU, and timed on an idle machine.
The reference path, today's :class:`~ctis.inverters.MartInverter` through :mod:`named_arrays`,
is the standard throughout, since it is already validated.
At ESIS scale, where it cannot run, the standard is the product of tempest.

.. list-table::
    :header-rows: 1
    :widths: 10 50 40

    * - Milestone
      - Correct when
      - Fast when
    * - M1
      - The device tests of #69 pass on the GPU runner of regridding
      - Device transpose at or under 166 ms for 35M weights
    * - M2
      - A ``torch`` tensor resamples to the same result as a :mod:`numpy` array,
        with no copy
      - No target
    * - M3
      - Block-diagonal products equal ``regrid_from_weights()``
        and the conservative transpose equals ``transpose_weights_conservative()``,
        bit for bit; GPU assembly equals host assembly;
        a float32 matrix applied to float32 values returns float32.
        All four pass
      - One launch per product;
        the two products together no slower than cuSPARSE from 17M weights up;
        assembly in about 0.5 s per 145M weights.
        It met all three as a draft
    * - M4
      - Device weights match the host weights to 1e-12 in float64,
        compared as dense matrices once the ``-1`` slots are dropped,
        as the device tests of regridding compare them
      - The weights of the PSF tutorial and their transpose in under 1 s (0.95 s in the prototype)
    * - M5
      - On the host and on a GPU, in float64:
        the same iteration count as the reference path,
        and :math:`\langle \chi^2 \rangle` and the solution within 1e-10 of its,
        on all three benchmark problems.
        In float32, the same iteration count,
        and :math:`\langle \chi^2 \rangle` and the solution within 1e-5.
        A batch of frames gives the solutions of the frames solved one at a time,
        bit for bit.
        The host passes all three:
        on the benchmark problems its solutions agree with those of the reference path
        to 1.5e-14 of their peaks in float64 and to 2.3e-7 in float32,
        at the same iteration counts
      - On the host, the loop outside the two products takes less time than they do
        at the production size of ESIS.
        On a GPU, at least 6 times faster end to end on the PSF tutorial
    * - M6
      - On weights that fit, the streamed build equals ``Regridder.from_weights()``
        bit for bit once the exact zeros are dropped from both,
        for the forward operator and for the backprojection;
        each block's count agrees between the two passes
      - The production build, weights included,
        in under 10 minutes on the host and within the memory of a 128 GB workstation.
        Production assembly, beyond building the weights,
        in under a minute on an 80 GB GPU
    * - M7
      - On a grid of ESIS that fits both, with no lines tied,
        the fast path gives the images and, at a fixed iteration count, the solution
        of the reference :class:`~ctis.instruments.OptikaInstrument`
        within 1e-10 in float64,
        and within the tolerance of M5 in float32.
        Its variance agrees with that of the reference to 2e-3,
        since it takes one variance-to-mean ratio for each line.
        The host passes:
        on two lines of the flight model, with 6″ cells and 6 velocity bins,
        the images agree to 9e-15 of their peak and the variance to 6e-4,
        and after four iterations the solution agrees
        to 1.6e-14 in float64 and to 1.5e-7 in float32
      - The weights of one spectral line of ESIS at production
        in under 20 s on the host and under 10 s on a GPU.
        The host takes 14.9 s
    * - M8
      - Frame 15 on a coarse grid, on one model of the instrument
        and at a fixed iteration count,
        matches ``reproduce_level4.py`` of tempest
        within a tolerance agreed before the run.
        Then the 30-frame cube at production is compared
        with the distributed Level-4 FITS files, each frame at its recorded iteration count,
        and the differences are reported beside what has changed in the model since
      - The 30 frames at production in under an hour on the host.
        On an 80 GB GPU, no slower than tempest,
        which ran them in about 10 minutes on an H100
    * - M9
      - With ``diffusion=None`` on the material of the sensor, no blur,
        and the solutions of M8 at a fixed iteration count unchanged;
        with diffusion on, the images of :mod:`optika` to rounding
        for a line of one wavelength, and a science check
      - Two more launches an iteration on a GPU, and no stored weights

The benchmark problems are the tutorial, the PSF tutorial and the 256 by 256 scene.
The host gates need no new CI.
ctis needs a GPU CI job before M4,
like the ``tests-cuda`` workflow of regridding,
which runs on the runner the ``GPU_RUNNER`` variable names.

Comparisons with tempest are made at a fixed iteration count.
Its loop stops on a change of 1e-2 in :math:`\langle \chi^2 \rangle`,
which rounding can move by an iteration,
so each frame is compared at the count recorded for it.
Its loop is also not the default of ctis in its threshold and first guess,
so M8 sets both explicitly;
its exponent has been that of ctis since ctis #42.
The first guess matters most,
since its width sets how strong a ghost the first update of MART leaves;
see `Frame 15 on the host`_.

Memory at ESIS scale
--------------------

The ESIS production grid, 0.75″ pitch and 24 velocity bins,
needs about 48.5 GB in float32:
it fits an 80 GB GPU, not a 24 GB one,
and it fits the host of a 128 GB workstation,
with room for four frames at once at about 73 GB.
Only the production row is measured, by the count of tempest of 2.21 billion weights;
the others scale it by grid.
Today's model is consistent with that count:
one spectral line built with optika 3.9.0 holds 312 million weights that are not zero,
which over seven lines like it is about 2.2 billion.

.. list-table::
    :header-rows: 1

    * - Grid
      - Weights per direction
      - Forward (GB)
      - Backprojection (GB)
      - MART arrays (GB)
      - Total, float32 (GB)
      - Total, float64 (GB)
    * - 0.75″, 24 bins (production)
      - 2.21 billion
      - 17.7
      - 22.7
      - 8.1
      - 48.5
      - 74
    * - 1.0″, 24 bins
      - 1.72 billion
      - 13.8
      - 16.6
      - 4.6
      - 35.0
      - 53
    * - 0.75″, 14 bins
      - 1.29 billion
      - 10.4
      - 13.2
      - 4.7
      - 28.3
      - 43
    * - 1.5″, 24 bins
      - 1.29 billion
      - 10.4
      - 11.6
      - 2.0
      - 24.0
      - 36
    * - 1.0″, 14 bins
      - 1.00 billion
      - 8.1
      - 9.7
      - 2.7
      - 20.4
      - 31
    * - 1.5″, 14 bins
      - 0.75 billion
      - 6.1
      - 6.8
      - 1.2
      - 14.0
      - 21

The costs are measured: 8 bytes per weight per direction in float32,
12 in float64, plus 8 per row.
The backprojection stores only the conservative values MART uses;
keeping the exact ones beside them would add 8.8 GB at production in float32.
The arrays of MART are counted in float32,
which the products of the ``Regridder`` now read and return.
The backprojection keeps each channel apart,
so at production it has 623M rows, whose pointers alone take 5 GB.
The scene is 1139 cells across at 0.75″,
from the raytrace field of the distortion fit padded by 1.25, as tempest builds it.
Fewer velocity bins shrink the problem most;
coarser cells help less, since each one touches more detector pixels.
Keeping the spectral lines on their own axis,
for the noise of the sensor from M7 and its blur from M9,
adds about 0.75 GB at production.

The matrices of M7 are measured at production for one spectral line and for two:
12.3 GB and 24.8 GB once built,
with a peak of 38.4 GB while those of two lines are assembled.
That is twice what the table allows a line,
since they keep the exact zeros of the field stop, a third of their entries,
and the grids which their conservative transpose was scaled from.
Seven lines built that way would take about 86 GB,
and about 134 GB at the peak of their assembly, which the host does not have to spare.
Built one wavelength at a time by M6,
without the exact zeros and without the grids,
the matrices of all seven take 41.6 GB in float32, with a peak of 58 GB.

Regenerate or cache
-------------------

The streamed build needs every block of weights twice.
Rebuilding them is now cheap enough to keep no cache:
about 5 minutes a run on the host and 2 on a GPU,
with nothing to store,
and nothing to invalidate when the optics, the grids or the code change.

What made rebuilding slow was the host-side preparation in :mod:`optika`,
which distorts every vertex of the scene and evaluates the vignetting of every cell:
22.2 s per spectral line when first timed, and 28.1 s on 2026-11-12,
nearly all of it arithmetic on one thread over arrays of 124 million points.
From :mod:`named_arrays` 2.20.0 a compiled kernel evaluates those polynomials,
and the preparation takes 3.3 s.
Building the weights is now most of a line on the host.

.. list-table::
    :header-rows: 1
    :widths: 52 24 24

    * - Step, for one spectral line at production
      - named-arrays 2.18.0
      - named-arrays 2.20.0
    * - Distortion
      - 17.1 s
      - 1.3 s
    * - Vignetting
      - 10.3 s
      - 1.2 s
    * - Field stop, effective area and their product
      - 0.8 s
      - 0.9 s
    * - Preparation in :mod:`optika`, in all
      - 28.1 s
      - 3.3 s
    * - Weights on the host
      - 15.8 s
      - 15.2 s
    * - Transposed weights of :mod:`optika`, which repeat the preparation
        and which the operator replaces with its own conservative transpose
      - 36.6 s
      - 9.4 s

.. list-table::
    :header-rows: 1
    :widths: 44 22 34

    * - Way to supply every block twice
      - Per run, production grid
      - Needs
    * - Rebuild everything each pass, on the host
      - About 5 minutes
      - Nothing extra
    * - Rebuild everything each pass, on a GPU
      - About 2 minutes
      - Nothing extra
    * - Disk cache of the compacted forward weights
      - 38 s
      - 26.5 GB of NVMe, built once and rebuilt whenever its inputs change

The rates are measured for one spectral line (four channels, 24 velocity bins)
on the flight 1 model of ESIS, and scaled to its seven lines.
Those of the host were timed on 2026-11-12, on 48 threads,
with optika 3.9.0 and regridding 3.6.0:
18.5 s a line, so 4.3 minutes for both passes.
The GPU build, 3.2 s for the 557M slots of a line on an RTX 4090,
and the disk cache, on an NVMe SSD reading 3.0 GB/s
with pinned copies between host and GPU at 13 GB/s,
were timed in October;
with the preparation of today a line takes 6.5 s on a GPU, so 1.5 minutes for both passes.
Assembly adds 16 s on a GPU and,
scaled from a matrix 14 times smaller, about half a minute on the host.
Linearizing the optics takes another 6 s per line once, which esis already caches.
On 2026-11-23, with optika 3.9.1 and regridding 3.8.0,
the host built both matrices of all seven lines in 7.4 to 7.9 minutes,
both passes and the assembly included.

Frame 15 on the host
--------------------

From 2026-11-24 to 2026-11-26, frame 15 of the flight was inverted on the host at production,
with throwaway scripts outside the repositories.
The model followed tempest as far as ctis could then:
the seven spectral lines of its five windows, each on its own instead of tied,
at ±210 km/s in 24 velocity bins and 0.75″ cells,
on the flight model of esis #91;
as the support, the octagon of the field stop made 3% larger,
outside which the first guess is zero, and so the solution too;
as the first guess, a Gaussian profile at rest in every line, scaled to the images;
the median of the pixels outside the footprint of the support subtracted from each channel;
and MART with an exponent of 1 and a threshold of 1e-2.
No pixels were left out:
ctis could not leave any out until ``where_sensor``, which came later.
The same matrices then made synthetic frames with known Doppler shifts,
whose model is exact and whose noise is that of the sensor.

What it showed of the model
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **The channels of the flight differ in throughput, as tempest found.**
  The model gives the four channels about the same throughput,
  but the images of frame 15, inverted as they came,
  held 1.232, 0.822, 1.240 and 0.827 times the light which the solution put in them:
  no one scene can match all four.
  Rescaled to the model, the channels need factors of 1, 1.50, 0.99 and 1.49 relative to channel 0,
  close to those tempest recorded for this frame: 1, 1.492, 0.976 and 1.496.
  The throughput also changes with wavelength, differently in each channel.
  Against the model, the ratio of O V to He I is 1.053, 0.894, 1.076 and 0.956 in the four channels,
  close to the gains for each channel and window which the prototypes of tempest fitted,
  1.058, 0.900, 1.079 and 0.969, and which its production left out.
  Rescaled, the mean :math:`\chi^2` of the channels fell from 2.30, 1.66, 3.23 and 1.46
  to 0.36, 0.56, 0.83 and 0.40, after 18 iterations both times.
- **The scene holds a fifth to two fifths of the radiance of the distributed product.**
  Summed over its 24 bins and averaged over the support,
  in the nominal unit of both, photons per Å, s, cm² and deg²,
  the solution holds 0.20 of the radiance of the FITS files of tempest in He I,
  0.27 in O III, 0.37 in O IV, 0.40 in Mg X and 0.39 in O V.
  The export of tempest gives that unit to its solution,
  and its production left out the gains of each channel and window;
  the cause was not looked for.
  Such sums compare only at the same number of bins:
  6 bins would give a quarter of them.
- **The support of tempest reaches past the field stop of today's model.**
  24,470 cells of the support, up to 10 deep along its edge,
  lie outside the field stop which esis #91 measured.
  No pixel sees them, so MART never changes them, and they keep the first guess:
  a Doppler shift of exactly zero,
  and in O IV and Mg X 610 twice the intensity of the field around them.
  The distributed product has no such cells.
- **The images hold light beyond the edges of the field, which the model lacks.**
  Beyond the red edge of every image of O V the frame holds 8 to 11 electrons a pixel,
  against about 120 inside the image,
  and 2.4 to 6.9 above and below it, where the model predicts none:
  the wing of an image, from a PSF or from scattered light,
  neither of which this model or that of tempest has.
  MART can put light beyond the red edge of a line only into redshifted voxels at the edge,
  so the inversions on the host and of tempest both redden the edges of the field.
  Weighted by intensity, the band within 8 cells of the edge
  is +13.8 km/s in the product of tempest,
  and on the host it grows with the iterations, from +5.1 km/s after one update to +21.1 after 18;
  three of its eight sectors reach +19 to +29 km/s in both.
  A synthetic frame with no flows and no wing grew a band of +10 km/s too,
  so the wing is not the only cause.
  The first look clipped every image at zero,
  the real ones after subtracting the pedestal and the synthetic ones after adding their noise,
  which gives their blank pixels a positive mean;
  that clip is suspected, and untested.
- **A smooth mismatch across each image changes no Doppler shift.**
  The images over those of the solution rise by 6 to 16% across the octagon of O V,
  toward longer wavelengths, in every channel.
  A flat field of degree 4 for each channel removes the rise,
  and lowers the mean :math:`\chi^2` of the channels from 0.35, 0.56, 0.83 and 0.40
  to 0.28, 0.42, 0.80 and 0.35,
  but leaves the Doppler shifts of O V as they were:
  +18.0 km/s along the edge against +17.7,
  and an rms of 1.66 km/s either way more than 30 cells inside the edge, smoothed over 12″.
  So the vignetting of the model does not cause the texture of the Doppler shifts,
  and nor does a misalignment of the channels,
  which would leave a gradient across the field: the map has none of 0.5 km/s or more.
- **Pixels left in the fit leave lines in the scene.**
  With the shadow of the storage mask on each sensor left in the fit,
  MART darkens the scene along straight lines to match it,
  which show as red and blue streaks in the Doppler shifts of He I, as lines in O III,
  and as lines in the residuals of the other channels.
- **The mean** :math:`\chi^2` **of a channel counts its blank pixels, and the untied lines fit the noise.**
  ctis and tempest both average over every pixel of a channel,
  since the read noise leaves none without variance,
  and 17 to 20% of each sensor gets no light:
  those pixels average about 0.43 far from the images, where they hold read noise clipped at zero,
  and 0.87 near them, where the wing is.
  Both also rescale the images of a channel without rescaling their noise,
  which scales the :math:`\chi^2` of the channel by about the factor.
  Over the lit pixels alone and against the noise of the sensor,
  the rescaled frame gives 1.02, 0.81, 1.87 and 0.65 after 5 updates,
  where the mean as tempest defines it matches that of its product,
  and 0.47, 0.44, 1.35 and 0.27 after 18, where MART stops:
  below 1 in every channel but channel 2.
  Channel 2 fits worst.
  Left out of the inversion, it is predicted by the other three with a mean of 3.7,
  against 1.7 on a synthetic frame with an exact model,
  and its O V is 7% brighter than they predict.

Doppler shifts
~~~~~~~~~~~~~~

The Doppler shifts here are those of O V, the brightest line,
read as the centroid of each spectrum unless said otherwise.

- **The first update of MART puts red below every bright feature and blue above it.**
  All four channels of ESIS disperse a redshift toward the same side of the scene,
  +y, at 22.7°, 67.5°, 112.7° and 157.4° from +x,
  by 0.016″ to 0.039″ along y for each km/s.
  So the first backprojection, from a first guess at rest,
  finds the light of a bright feature in the red voxels of the cells below it
  and in the blue voxels of the cells above it.
  In frame 15 the product of intensity and Doppler shift then correlates
  with the gradient of the intensity along y, by 0.92 after one update,
  and not with the gradient along x.
  Later updates undo this ghost only in part:
  where the rule of MART stops, after 18 updates, the correlation is 0.24,
  and in the product of tempest it is 0.20.
  Fitted to the two gradients, the product has a coefficient along y
  of 13.7 there and of 12.8 for tempest.
  Synthetic frames with no flows and an exact model show the same ghost,
  correlated by 0.94 after one update and 0.44 after 20, with a coefficient of 11.3,
  so MART makes it from the geometry of the instrument, with no help from the Sun.
  Nor is it a misalignment:
  predicted from the other three, each channel lines up with its image to within 0.1 pixel,
  and moving the channels by their measured offsets, or by 0.3 pixel across the dispersion,
  changes nothing.
  A PSF wider across the dispersion makes the ghost about 30% stronger.
- **The width of the first guess sets how strong that ghost is.**
  Tempest starts each line from a Gaussian of its thermal width:
  20 km/s for He I, 23.0 for O III, 24.4 for O IV, 28.8 for Mg X and 26.1 for O V.
  The first look began with 70 km/s for every line,
  which on the frame with no flows left a ghost about four times as strong after 20 updates:
  a coefficient of 41 against 11,
  and an rms of 1.28 km/s against 0.43 more than 30 cells inside the edge, smoothed over 12″.
  On frame 15 it left a correlation of 0.46 where MART stopped, against 0.24,
  and an rms inside the field of 1.66 km/s against 0.74, where the product of tempest has 1.00.
- **Stopped at the** :math:`\langle \chi^2 \rangle` **of tempest, MART is still in the ghost.**
  The rescaled frame reaches the mean :math:`\chi^2` of the product of tempest,
  1.22 by its definition, after 5 updates,
  where the ghost still correlates by 0.59.
  The rule of MART, a fall of less than 1e-2, stops after 18,
  and tempest, by the same rule, recorded 19 iterations for this frame.
  So M8 matches the stopping rule of tempest, not its :math:`\langle \chi^2 \rangle`.

Since the first update makes the ghost,
a run can hold the spectra to the profile of the first guess while MART fits the intensities,
and free them after.
Four ways of running MART were compared.
*One-stage* is MART as it is, for 28 updates.
*Two-stage* starts with an intensity stage of 8 updates,
after each of which the spectrum of every line in every cell
is set back to the profile of the first guess at rest, with the total MART gave it,
and ends with 20 updates of MART as it is.
*Three-stage* puts a shift stage of 10 updates between those two,
after each of which every spectrum is set to the profile of the first guess,
moved by k times the change MART made to its centroid, within ±200 km/s.
*Flat* is MART as it is, from a first guess flat in velocity,
each line's total spread evenly over its 24 bins.

- **An intensity stage removes the ghost, and keeps real flows.**
  On frame 15, after the 28 updates of two-stage,
  the correlation is 0.06 and the coefficient 3.1,
  against 0.24 and 13.7 for MART as it is, where its rule stops it,
  and the rms inside the field is 0.60 km/s against 0.74.
  On the frame with no flows, the coefficient is 1.0 against 11.3,
  and the rms 0.13 km/s against 0.43,
  so the ghost is much of what MART as it is shows inside the field,
  and little of what two-stage shows.
  A bright feature near (50″, -75″), 31 times the median intensity,
  keeps ±45 km/s in both runs, where the frame with no flows gives it ±8:
  a real flow, toward the observer and away at once.
  The red band along the edge is unchanged, at about +20 km/s.

To score the runs against real flows,
the O V of a synthetic frame was given the spectra of a raster of the quiet Sun by SUMER,
from 16:07 on 1996-09-16 (``esis.flights.f1.data.synth.scene_sumer()``),
rebinned to the 24 velocity bins and the 0.75″ cells,
mirrored to fill the field, and scaled to the O V of frame 15;
the other lines kept spectra at rest.
The raster covers 23% of the field.
Its Doppler shifts have an rms of 5.4 km/s from cell to cell,
3.2 km/s smoothed over 3″ and 1.8 km/s over 12″.
Each run is scored over the 133,560 cells of the raster itself,
in single cells and smoothed by Gaussians of 3″ and 12″,
weighted by the intensity of each map, over those cells alone:
by the slope of the recovered shifts against the true ones,
their correlation, and the rms of their difference.

.. list-table::
    :header-rows: 1
    :widths: 28 24 24 24

    * - Run
      - Single cells
      - Smoothed over 3″
      - Smoothed over 12″
    * - One-stage
      - 0.48, 0.47, 5.6 km/s
      - 0.37, 0.48, 3.0 km/s
      - 0.21, 0.50, 1.65 km/s
    * - Two-stage
      - 0.42, 0.59, 4.5 km/s
      - 0.33, 0.74, 2.4 km/s
      - 0.20, 0.84, 1.55 km/s
    * - Three-stage, k = 1
      - 0.51, 0.54, 5.1 km/s
      - 0.38, 0.77, 2.3 km/s
      - 0.24, 0.85, 1.49 km/s
    * - Three-stage, k = 3
      - 0.59, 0.47, 6.4 km/s
      - 0.45, 0.76, 2.3 km/s
      - 0.30, 0.83, 1.44 km/s
    * - Three-stage, k = 5
      - 0.62, 0.43, 7.5 km/s
      - 0.49, 0.75, 2.3 km/s
      - 0.34, 0.80, 1.42 km/s
    * - Three-stage, k = 10
      - 0.64, 0.22, 15.1 km/s
      - 0.51, 0.38, 4.4 km/s
      - 0.45, 0.57, 1.64 km/s

- **The larger the flow, the less of it MART recovers.**
  Split into bands of scale by differences of Gaussians,
  three-stage at k = 5 recovers 0.65 to 0.77 of the shifts up to 6″,
  0.43 of those between 6″ and 12″, 0.22 between 12″ and 24″, 0.12 between 24″ and 48″,
  and none above,
  and two-stage recovers 0.47 to 0.56 between 0.75″ and 6″, then 0.24, 0.08, 0.03 and none.
  So the small features, the red patches of the network and the pairs of red and blue,
  are recovered in place,
  but the broad blue regions of the raster, tens of arcseconds across, are missing from every map.
  The mean over the field is not recovered at all.
  Every run errs by about +0.9 km/s on average over single cells,
  where the truth has a mean of -0.88 km/s,
  nearly all of it in dim cells: weighted by intensity, its mean is -0.03 km/s.
- **Two-stage is the cleanest, and a shift stage scales its flows up.**
  Two-stage has the smallest errors in single cells,
  and none of the streaks along x of one-stage,
  nor its bands of blue and red along the top and bottom of the raster,
  but its shifts are pale: an rms of 1.41 km/s over 3″, where the truth has 3.20.
  In every band of scale up to 12″,
  three-stage at k = 1 correlates with the truth as two-stage does,
  0.81 against 0.80 between 1.5″ and 3″, for one,
  but with a larger slope in every band, 0.65 against 0.56 there:
  the shift stage scales the recovered flows up without changing their pattern.
  A larger k scales them further, to 0.74 there at k = 5,
  at the cost of noise in single cells,
  and k = 10 diverges:
  at the end of its shift stage the mean :math:`\chi^2` is 3.17,
  and 40,820 cells are beyond 50 km/s.
- **The centroid reads a Doppler shift best.**
  Read at the median of each spectrum, at its centroid within 52.5 km/s of the median,
  or at its peak, every run recovers less than at the centroid:
  for two-stage, over every cell of the field, single cells correlate with the truth
  by 0.49, 0.51 and 0.26 those ways, against 0.58 at the centroid.
  A shift stage which follows the medians or the peaks of the spectra recovers less too.
  The recovered spectra are lopsided, with the far flank on the side of the flow,
  and their cores sit at about half the true shift,
  so the centroid, which weighs the flanks, reads more of it than the peak or the median.
  The shift is not lost to the wings,
  which hold 8 to 9% of the flux in the recovered spectra as in the true ones.
  The red band along the edge lies in the wings, though:
  on frame 15, a three-stage run whose shift stage follows the peaks, read at the peaks,
  has +9.7 km/s there, against +23.7 when it follows and is read at the centroids.
- **A flat first guess recovers the full shift, with a ghost five to eight times as strong.**
  On a synthetic frame whose spectra were moved by an invented field of flows,
  6 km/s rms on a scale of 4″ and unrelated to the intensity,
  MART from the flat first guess recovered 0.81 of the shifts over 3″ after 56 updates,
  against about half from the Gaussian guess.
  But its ghost was five to eight times as strong,
  with bands of red and blue along y on every bright feature,
  its correlations over 3″ were 0.38 to 0.46, and its errors 7.5 to 10 km/s.
  So the shrinkage comes from the shape of the Gaussian guess, not from its being at rest,
  and a flat guess is no way out.
- **How a Doppler map is scored moves its scores a lot.**
  The smoothed scores of the first look were first taken only over the cells
  whose smoothed intensity is at least a fifth of its largest value.
  Over 3″ that keeps the brightest 37% of the raster, where flows are recovered best:
  three-stage then correlates by 0.87 to 0.89 over 3″, against 0.75 to 0.77 over every cell.
  The table above is over every cell;
  the invented flows and the flat guess were scored the first way only.
  And the truth repeats the raster in mirror copies,
  which put seams along its edges and repeat its largest scales;
  passes of SUMER side by side would avoid both.

So M8 keeps the thermal widths of the first guess of tempest and its stopping rule,
normalizes each channel of each frame,
cuts its support to the field stop of its model,
leaves out the pixels tempest left out, with ``where_sensor``,
and reads Doppler shifts as centroids.
How much of a Doppler shift MART recovers, and the light which the model lacks,
are open; see `Risks and open questions`_.

The coarse pass of frame 15
---------------------------

From 2026-12-04 to 2026-12-14, frame 15 was inverted again on the host,
with throwaway scripts outside the repositories,
in the coarse pass of a run in two passes:
every line which CHIANTI gives the quiet Sun in the passband,
at 0.2% of O V and later at 0.05%, 70 lines of 23 ions against the seven of tempest,
at 1.5″ and in 3 velocity bins over ±60 km/s.
Each round inverted the frame,
then fitted the factors around the matrices with the scene held,
the part common to every channel left to the scene,
until they settled, in a few rounds;
the later runs held MART to 13 updates,
so that models are compared at the same point,
and took about 25 minutes, with a peak of 31 GB.

What it settled
~~~~~~~~~~~~~~~

- **Two passes.**
  A coarse pass with every line removes the faint ones,
  which carry about 5% of the light,
  and a fine pass inverts the seven lines of tempest
  on the frame less the image of the others.
  On frame 15 that lowered the light left in the strip past the red edge of O V
  from 9 to 16 electrons a pixel to 2 to 3,
  and the redshift of the band along the edge of O V from +18.2 km/s to +8.5,
  against +13.8 in the product of tempest.
  The maps of the faint ions are not solar,
  correlating by 0.13 or less with those of O V and He I:
  MART uses them as smooth fillers, so they serve only to be subtracted.
- **A gain and a slope in wavelength for each channel.**
  They lowered the :math:`\chi^2` of the frame from 1.95e7 to 5.24e6.
  A gain for each channel and ion lowered it by only 1.5e4 more,
  and its gains for the faint lines drifted from round to round
  without changing it, so the product needs no gain for each window.
- **The vignetting of the model is too strong between channels.**
  A quadratic factor on the sky for each channel,
  the exponential of terms in :math:`x`, :math:`y`, :math:`x^2`, :math:`xy` and :math:`y^2`,
  each of which sums to zero over the channels,
  lowered :math:`\chi^2` by about 4%.
  The images keep 0.4 to 0.75 of the differences between channels
  which the raytrace of the model gives.
  A power of the raytraced vignetting for each channel
  came out the same in frames 5, 10 and 25 to within 0.013,
  so this is a calibration of the flight, to be fitted once, not for each frame.
- **The coarse pass bent the vignetting with wavelength.**
  Its linear system, fitted over the whole passband, 558 to 663 Å,
  made the vignetting between channels up to 17% weaker at He I than the raytrace,
  where one fitted over the seven lines of tempest does not.
  The aperture of the filter, 15 mm across and 200 mm before each sensor, causes it:
  with the aperture opened, the vignetting is the same at every wavelength of the passband.
  The real shadow of the aperture clips one corner of each sensor, about 150 pixels across,
  and dims the light past the red edge of O V by 0.4 to 2%.
- **The constant of each channel is light which enters with the door open.**
  9.0, 6.5, 5.7 and 13.1 electrons a pixel, nearly uniform,
  in every frame from 11 to 43, while the door is open,
  and the same while the light of the passband changes 14 times with the altitude of the rocket,
  so it is not light of the passband,
  and is likely visible or ultraviolet light which leaks in.
  The zero level of Level-1 is right: rebuilt from Level-0, it agrees to 3e-3 electrons.
  A constant for each channel holds this light;
  a quadratic over the sensor, or the shape it has in frame 44,
  where the door closes on it, changed nothing the product needs.

What it left as a fitted term
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **A smooth light past the red edge of O V.**
  The light left beyond the red edge of O V,
  where only faint lines land, is smooth, and falls with wavelength.
  Modeled as the Lyman continuum of hydrogen,
  the map of He I imaged through the matrices of O V at every wavelength of the passband
  with the slope of the atlas of SUMER, and fitted for each channel,
  it fits the red end, and the faint lines red of O V come back to the ratios of CHIANTI.
  Its amplitude is 2.09, 1.94, 2.03 and 2.57 times the quiet Sun of SUMER:
  about twice, and a quarter higher in channel 3 than in the others.
  One amplitude for every channel costs 0.1% of :math:`\chi^2`.
  Neither the shadow of the filter, nor the response of each channel,
  nor the slope of its gain, nor the shape of the light of the open door,
  nor streaks of light scattered by the gratings, nor a halo,
  explains the difference between the channels.
  The coarse pass keeps it as a fitted term, and its cause is open.

What it did not decide
~~~~~~~~~~~~~~~~~~~~~~

- **Light spread from the images themselves.**
  A halo of exponentials from 8 to 512 pixels wide,
  streaks along the dispersion, and the PSF of the instrument paper
  each fit the light outside the images better and the images themselves worse.
  With the continuum, an isotropic halo lowered :math:`\chi^2` outside the images by 50,000
  and raised it inside by 122,000;
  fitted to the light outside the images, the PSF of the instrument paper
  came out at 1.01 to 1.14 times its own weight.
  But inside the images MART fits the noise,
  so a model which spreads light scores worse there even if it is right;
  see `Risks and open questions`_.
  Only pixels left out of the fit can decide,
  and the question goes to M9, with the blurs beside the matrix.

Risks and open questions
------------------------

GPU memory is the main risk on a GPU, and the reason the host comes first.
On the host the main risk is the comparison with tempest,
whose model of the instrument has since moved.
The rest are questions to settle before the milestone that needs them.

- **GPU memory (M6, M8).**
  The ESIS production grid needs about 48.5 GB in float32,
  so an 80 GB GPU like the H100 tempest used.
  A 24 GB card fits 14 velocity bins at 1.0″ only tightly;
  see `Memory at ESIS scale`_.
  Moving the operators of one channel at a time onto a 24 GB card does not help:
  the copies alone would take about 3 s an iteration,
  more than the products take on the host.
- **The model of the instrument has moved since tempest (M8).**
  The distributed product was made in August with optika 2.1.0.
  Since then the quantum efficiency of the sensor has changed,
  from 30% to 28% at O V between optika 3.7 and 3.9 alone,
  and the distortion of the flight model has been fitted again in esis #91.
  A run on today's model cannot match the FITS files to rounding, whatever the code.
  So M8 has two gates:
  the new code against the script of tempest on one model and a coarse grid,
  held to a tight tolerance,
  and the production cube against the FITS files,
  with the differences reported beside these changes.
  The first needs the script of tempest to run on today's versions, which is unchecked.
- **The time of MART on the host (M8).**
  On the matrices of M7 at production, an iteration took 1.0 s for one spectral line
  and 1.9 s for two, so about 6.5 s for the seven lines of ESIS:
  nearly three times the 2.3 s scaled before from a synthetic operator 14 times smaller.
  On those of M6, without the exact zeros, an iteration for all seven lines and one frame
  took 5.4 to 6.1 s in the benchmark of M6 and 4.0 s on frame 15 of the flight,
  and four frames at once took 0.6 of the time of the four one at a time.
  Tempest recorded 558 iterations for the 30 frames, 16 to 19 for each,
  so on the host they would take 37 to 57 minutes one at a time
  and 22 to 34 minutes in batches of four,
  plus 7 to 8 minutes to build the matrices once,
  against the hour of the gate of M8.
- **A** ``device`` **option or a separate inverter (M5).**
  The design assumes the fast path goes inside :class:`~ctis.inverters.MartInverter`,
  on a GPU behind a ``device`` option, rather than in a separate inverter.
  On the host this is settled:
  the fast path is what :class:`~ctis.inverters.MartInverter` runs
  whenever the instrument provides its matrices,
  and the reference path serves the instruments which cannot, and the tests.
  The ``device`` option is still to come.
  The export of the matrices runs on the host, with :mod:`numpy` and :mod:`scipy`,
  so once the matrices can live on a GPU it copies them to the host first,
  and notes in the file where they were built,
  since those built on a GPU differ slightly from those built on the host.
- **The width of a batch of frames (M8).**
  :class:`~ctis.inverters.MartInverter` solves every frame of the images it is given at once.
  At production four frames fit in the host, not thirty,
  so either the caller passes four at a time, or the inverter takes a limit.
- **Regenerate or cache (resolved).**
  Rebuild.
  Since :mod:`named_arrays` 2.20.0 the preparation in :mod:`optika`
  takes 3.3 s per spectral line instead of 28.1,
  and a run builds every block twice in about 5 minutes on the host,
  with nothing to store or invalidate.
  See `Regenerate or cache`_.
  A file of exported matrices is not a cache:
  nothing in ctis reads one back into an inversion,
  and the file is for codes which are not ctis.
- **Sorting for CSR (resolved).**
  The ``Regridder`` sorts one block of weights at a time
  and places it at the cursors of its rows,
  so assembly needs one block's sort beyond the matrix, not a second copy of it.
- **optika weights on the GPU (M7).**
  The device clipping needs a uniform, axis-aligned output lattice,
  which the pixel grid of a sensor is,
  and from optika 3.1.0 ``LinearSystem.weights()`` takes a ``device``
  and passes it to ``named_arrays.regridding.weights()``
  (`optika #229 <https://github.com/sun-data/optika/pull/229>`__).
  ctis allows optika 3.1,
  so :class:`~ctis.instruments.OptikaInstrument` needs only to pass its device on.
  The distortion, vignetting and effective area are still prepared on the host,
  now in 3.3 s per spectral line at production;
  see `Regenerate or cache`_.
- **named-arrays cannot hold device arrays.**
  The GPU path converts at its boundaries, which costs little.
  A ``torch`` backend for :mod:`named_arrays` would remove that,
  but is a far larger project.
- **Which stopping rule (M5).**
  The fast path should keep that of the reference path:
  today ctis stops when :math:`\langle \chi^2 \rangle` improves by less than 1e-3.
  Tempest used 1e-2, and the PSF tutorial stops at :math:`\langle \chi^2 \rangle \leq 1`.
  On frame 15, stopping at the :math:`\langle \chi^2 \rangle` of the product of tempest
  would stop after 5 updates, inside the ghost of the first update,
  where the rule of tempest stops after 18;
  see `Frame 15 on the host`_.
- **Coordination (M3, M8).**
  M3 generalizes the ``torch`` ``Regridder`` of a teammate,
  and M8 ports the tempest scripts of the same teammate.
  M3 needs that teammate's review,
  and M8 is ours, as agreed on 2026-12-03.
- **Which pixels to leave out (M8).**
  ctis can leave pixels out of the fit, with ``where_sensor``,
  but which ones is for esis to measure.
  The widths of the shadow of the storage mask on each sensor
  were measured from the Level-1 images in July,
  and should be measured again, since those images have been reduced differently since.
- **How the lines of an ion are weighted (resolved).**
  As tempest weights them, in ctis #57.
  The scene of an ion is on a grid of velocities,
  and each of its lines images it at its own rest wavelength with a fixed photon ratio,
  :math:`r_l`.
  The matrices keep each line apart, as a voxel of its own,
  which takes the scene of its ion times its ratio on the way in,
  so each line has its own gain and variance-to-mean ratio.
  The backprojection of an ion sums the conservative transposes of its lines,
  each times its share of the photons of the ion which reach the sensors,
  :math:`\alpha_l = r_l \Phi_l / \sum_m r_m \Phi_m`,
  where :math:`\Phi_l` is the sum of the weights of the line,
  found in the first pass of the build,
  before the response of the sensor turns the sum into the scene.
  The scaling of a backprojection otherwise cancels in MART,
  so this weighting is the one choice in its values that changes the solution.
  Which lines an ion emits, and their ratios, are for esis to say,
  so regridding knows nothing of ESIS.
  The export of the matrices follows the tied model as long as its operators keep their layout:
  rows for each channel and line, and columns for the scene of each channel.
  The tests of the export run on every instrument whose tests subclass those of a linear instrument,
  so a tied instrument whose operators break that layout fails them.
- **GPU-built weights differ slightly (M4, M5, M7, M8).**
  The GPU clipping keeps a few tiny overlaps the CPU build drops,
  under 1e-12 in the device tests of regridding.
  So M4, M5 and M7 compare to a tolerance,
  and a GPU-built Level-4 run will match neither tempest's nor the host's bit for bit:
  M8 needs a tolerance agreed before the run.
- **The second product of the noise model (resolved).**
  None is needed.
  A variance-to-mean ratio for each wavelength needs a second forward product,
  and tempest stores a second values array for it on the forward indices:
  8.8 GB at production in float32,
  beyond the 48.5 GB of `Memory at ESIS scale`_,
  and a quarter to two thirds more time for each iteration of the benchmark problems.
  The ratio changes by 0.2% within a spectral line,
  so with the lines on their own axis one ratio for each channel and line
  multiplies the image of that line, after the one product.
  See `Design`_.
- **How an instrument names its spectral lines (resolved).**
  With an axis of the coordinates of the scene, which the instrument names:
  ``axis_ion``, ``axis_line`` before 1.0.0,
  on :class:`~ctis.instruments.IdealInstrument`
  and :class:`~ctis.instruments.OptikaInstrument` alike.
  Each line has its own wavelengths along the wavelength axis,
  the same number for every line.
  Without the name nothing changes:
  a second axis of the wavelengths is still an axis of the instrument,
  which gives one image for each of its elements.
  The quantum yield of an :class:`~ctis.instruments.IdealInstrument`
  can differ from line to line and stay on the matrices.
  An ion which emits several lines names them with ``axis_line``,
  and gives their rest wavelengths and ratios with ``wavelength_line`` and ``ratio_line``,
  on a scene given on a grid of velocities.
- **A scene in units of energy (resolved).**
  The matrices of :class:`~ctis.instruments.OptikaInstrument` take a scene in photons,
  the unit its backprojection returns by default.
  A first guess in units of energy is inverted on them too:
  it is divided by the energy of a photon at each wavelength,
  as the sensor of optika divides a scene in units of energy,
  and the solution is given in the units of the guess.
  The instrument asks its sensor whether it divides such a scene that way,
  and leaves the guess to the reference path if it does not.
- **The methods of the instrument compute the weights again (M8).**
  The matrices of :class:`~ctis.instruments.OptikaInstrument` are assembled,
  and the weights released, before the guess is looked at.
  So an inversion whose guess the matrices cannot take,
  such as one in units which they cannot convert to their own,
  is left to the reference path,
  which computes the weights a second time and holds them beside the matrices.
  So does imaging a solution with the instrument afterward,
  since its ``image`` is computed from the weights and not from the matrices.
  The production grid has no room for both.
- **Charge diffusion changes Level-4 (M9).**
  From optika 4.0, the noise-free model of a sensor includes charge diffusion,
  so MART also undoes the diffusion blur,
  and Level-4 reconstructions will differ from those of tempest.
  ctis needs optika 4.0 from M9 on, and supports nothing older.
  M8 therefore reproduces tempest on optika 4.0 with ``diffusion=None``
  on the material of the sensor, which blurs nothing.
  Such a sensor is not that of optika 3 in its noise:
  at 63 nm and -55 °C, at normal incidence, the variance-to-mean ratio of the e2v CCD97
  is 3.80 without diffusion and 1.92 with it,
  where optika 3 gave the sensors of ESIS about 1.99.
  The update of MART does not use the variance, so the solution
  after a given number of iterations is unchanged,
  but the mean :math:`\chi^2`, and any stop which reads it, is not.
  A first check of the science, on a scene of O V from IRIS
  imaged by the Level-4 instrument of ESIS on a 120 arcsec field
  with the noise of the sensor of optika 4.0.0,
  found the blur worth having in the model:
  stopped at a mean :math:`\chi^2` of one, the rms error of the cube
  fell from 0.40 to 0.35 of its rms at active-region brightness
  and from 0.45 to 0.42 at coronal-hole brightness,
  with about the same noise and about twice the iterations.
  A kernel 20% too narrow or too wide kept most of that.
  Past that stop the model with the blur gains noise faster,
  and at coronal-hole brightness it ends worse than the model without,
  so a stop on :math:`\chi^2`, which ctis lacks, matters more with the blur.
  The tied lines of ESIS and its production field are still to be checked.
  optika 4.0.0 was released on 2026-12-30.
- **Blurs beside the matrix are folded into the export (M9).**
  From M9 the forward model is the matrix followed by the blur of the sensor,
  which the matrix does not hold.
  The collaborators who read the export want one matrix which is the whole model,
  as the format has given them so far,
  so ``matrices()`` multiplies the blur into the matrices it gives:
  the forward matrix gives the blurred signal,
  and the backprojection starts with the transpose of the blur.
  The format of the file does not change, and neither does any code which reads it.
  The price is the size which the inverters avoid:
  a voxel has an entry for every pixel which the blur spreads its light into,
  so the matrices have several times the entries, 9 times on the small instrument of the tests,
  and at production the 28 to 40 times estimated above, which nothing holds.
  A grid coarse enough, or a field small enough, for the folded matrices to fit
  is what an export of ESIS with its blur needs.
  Writing the kernels to the file instead, with the step which applies them,
  as version 2 of its format, stays open for a reader which can apply them.
  An optical PSF applied the same way needs the same.
- **Exporting at ESIS scale.**
  The export folds the matrices with several arrays of 64-bit integers for each entry,
  tens of bytes an entry,
  which at production, 2.2 billion entries a direction,
  the host does not have beside the 41.6 GB of the matrices.
  A file at production would hold about 40 GB in float32 before compression,
  too much for a release on GitHub and close to the limit of a record on Zenodo.
  And :mod:`scipy` keeps the column indices of a matrix of more than :math:`2^{31}` entries
  in 64 bits, as cuSPARSE does,
  so a collaborator who loads it needs 8.8 GB more for each direction.
  Folding and writing one channel at a time, each into a group of its own,
  would bound the memory and let a collaborator read one channel.
  It waits until a collaborator needs ESIS at production.
- **Host time per GPU call (M5).**
  Each ``Regridder`` call spends about 0.2 ms on the host,
  in the launch of ``numba``, its array wrappers and the layout in ``torch``.
  That is why ``torch`` still wins a whole iteration on small problems:
  timed back to back, 0.9 ms against 1.1 on the tutorial,
  and 2.7 against 2.8 at 256 by 256.
  Launching without the wrappers of ``numba`` could cut it;
  at ESIS scale it is negligible.
- **How much of a Doppler shift MART recovers (M8).**
  On synthetic frames with the Doppler shifts of SUMER,
  MART recovers a third to a half of them over 3″,
  a fifth to a third over 12″,
  and nothing of their mean over the field;
  see `Frame 15 on the host`_.
  A Level-4 product with Doppler shifts needs that response measured and stated beside it,
  or a way of running MART which recovers more.
  An intensity stage removes the ghost of the first update,
  and a shift stage scales the recovered flows up without changing their pattern,
  but either in :class:`~ctis.inverters.MartInverter` would be new public API,
  and neither is designed.
  Not yet tried:
  shift steps split by scale, with the part over about 12″ scaled up the most;
  whether the images prefer the true flows at large scales,
  by their :math:`\langle \chi^2 \rangle` with and without them;
  a truth of passes of SUMER side by side instead of mirror copies of one;
  frame 15 itself with a shift stage;
  and a first guess for the intensity of Mg X from a DEM of AIA,
  which reaches the temperature of Mg X but not that of O V,
  and would help tell Mg X from O IV in the window they share.
  The archive of the flight holds only the 193 and 304 Å images of AIA,
  and registering AIA to ESIS is the main risk of that.
- **Light which the model lacks (M8, M9).**
  The images of frame 15 hold light beyond the edges of the field,
  which a model without a PSF or scattered light
  can explain only with redshifted voxels at the edge,
  so the edges of the field are red by about 14 km/s in the product of tempest
  and by about 20 km/s on the host.
  The coarse pass of frame 15 gave most of that light its place:
  the faint lines of the whole passband, a smooth light past the red edge of O V,
  and the light which enters with the door open.
  With the faint lines subtracted, the band along the edge of O V is red by 8.5 km/s.
  Light spread from the images themselves, by a PSF or by scattering, is undecided;
  M9 applies blurs beside the matrix, and an optical PSF can go the same way.
  Until then, the Doppler shifts near the edges of the field are not to be trusted.
  See `The coarse pass of frame 15`_.
- **The radiance of the distributed product (M8).**
  On today's model the scene of frame 15 holds a fifth to two fifths of the radiance
  of the FITS files of tempest, depending on the line, in the unit both give.
  Whether the export of tempest scaled its solution,
  or the model has changed that much since, is not known,
  and the second gate of M8, which compares the cube with those files, needs it known.
- **The throughput of each channel (resolved for the product).**
  The four channels of the flight differ in throughput by up to half,
  where the model gives them about the same,
  and their ratios of O V to He I differ from the model by 4 to 11%.
  Tempest normalized each channel of each frame to channel 0,
  and left out gains for each channel and window.
  The gates of M8 normalize the channels too.
  The product fits a gain and a slope in wavelength for each channel,
  and a correction of the vignetting between channels, in its coarse pass,
  and no gain for each window, which frame 15 showed it does not need;
  see `The coarse pass of frame 15`_.
  A normalization of each frame corrects the data, not the instrument,
  so exported matrices do not hold it,
  and a collaborator who inverts the frames of ESIS needs it described beside them;
  a gain fitted into the instrument would be in the matrices.
- **Comparing models inside the images (M8, M9).**
  At a fixed number of updates,
  the mean :math:`\chi^2` of MART inside the images of frame 15 is 0.55 to 0.75:
  it fits the noise, since on the grid of the coarse pass
  the scene has more unknowns than the frame has pixels.
  So a model which spreads light, or is smoother in any other way,
  scores worse there even if it is right,
  and only pixels left out of the fit can compare such models fairly.
