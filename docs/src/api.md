# API Reference

Every type and function of Shearlets, including the names it re-exports from
AbstractMultiscaleTransforms and MultiscaleFilterBanks.

```@meta
CurrentModule = Shearlets
```

## Module

```@docs
Shearlets
```

## Shearlet systems

```@docs
ShearletSystem
BandlimitedShearlets
NSSTShearlets
CompactShearlets
ShearletIndex
islowpass
subband_layout(::ShearletSystem, ::Tuple)
shearlet_spectra
```

## Transforms

The verbs of
[AbstractMultiscaleTransforms](@extref AbstractMultiscaleTransforms :std:doc:`index`),
for shearlet systems.  Every form also takes a workspace in place of the
system: `analyze(ws, x)`, `analyze!(c, ws, x)`, `synthesize(ws, c)`,
`synthesize!(x, ws, c)`, `analyze(f, ws, x)` and `synthesize!(f, x, ws)`.

```@docs
analyze(::ShearletSystem, ::AbstractArray{<:Number})
analyze!(::AbstractArray{<:Number}, ::ShearletSystem, ::AbstractArray{<:Number})
synthesize(::ShearletSystem, ::AbstractArray{<:Number})
synthesize!(::AbstractArray{<:Number}, ::ShearletSystem, ::AbstractArray{<:Number})
analyze(::Any, ::ShearletSystem, ::AbstractArray{<:Number})
synthesize!(::Any, ::AbstractArray{<:Number}, ::ShearletSystem)
ShearletWorkspace
make_workspace(::ShearletSystem, ::Type{T}, ::Dims) where {T <: Number}
make_workspace(::ShearletSystem, ::AbstractArray)
```

## Coefficients

```@docs
subband(::ShearletSystem, ::AbstractArray, ::Integer)
similar_coefficients(::ShearletSystem, ::AbstractArray)
```

## From AbstractMultiscaleTransforms

The generic types and functions of the transform interface that Shearlets
re-exports.

```@docs
AbstractMultiscaleTransforms.AbstractMultiscaleTransform
AbstractMultiscaleTransforms.AbstractTransformWorkspace
AbstractMultiscaleTransforms.transform
AbstractMultiscaleTransforms.nsubbands
AbstractMultiscaleTransforms.SubbandVector
AbstractMultiscaleTransforms.SubbandLayout
```

## Re-exported from MultiscaleFilterBanks

```@docs
FilterPair
CDF97
```
