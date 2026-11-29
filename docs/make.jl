using Documenter, DocumenterInterLinks
using Shearlets, MultiscaleFilterBanks, AbstractMultiscaleTransforms
using Documenter: Remotes

DocMeta.setdocmeta!(Shearlets, :DocTestSetup, :(using Shearlets, Random); recursive = true)
DocMeta.setdocmeta!(MultiscaleFilterBanks, :DocTestSetup, :(using MultiscaleFilterBanks, Random); recursive = true)

# Links into the manuals of the two dependencies (`@extref`).
links = InterLinks(
    "AbstractMultiscaleTransforms" => "https://hakkelt.github.io/AbstractMultiscaleTransforms.jl/stable/",
    "MultiscaleFilterBanks" => "https://hakkelt.github.io/MultiscaleFilterBanks.jl/stable/",
)

# Docstrings spliced from the dependencies `@ref` names that only their own
# manuals document; resolve those through `links`.
fallbacks = ExternalFallbacks(; automatic = true)

makedocs(;
    # MultiscaleFilterBanks and AbstractMultiscaleTransforms are listed because the
    # API page includes docstrings of names Shearlets re-exports; their other
    # names are documented in their own manuals, so `checkdocs` skips them.
    modules = [Shearlets, MultiscaleFilterBanks, AbstractMultiscaleTransforms],
    checkdocs_ignored_modules = [MultiscaleFilterBanks, AbstractMultiscaleTransforms],
    sitename = "Shearlets.jl",
    repo = Remotes.GitHub("hakkelt", "Shearlets.jl"),
    remotes = Dict(
        pkgdir(MultiscaleFilterBanks) => (
            Remotes.GitHub("hakkelt", "MultiscaleFilterBanks.jl"),
            "v$(pkgversion(MultiscaleFilterBanks))",
        ),
        pkgdir(AbstractMultiscaleTransforms) => (
            Remotes.GitHub("hakkelt", "AbstractMultiscaleTransforms.jl"),
            "v$(pkgversion(AbstractMultiscaleTransforms))",
        ),
    ),
    plugins = [links, fallbacks],
    authors = "Tamás Hakkel",
    format = Documenter.HTML(; canonical = "https://hakkelt.github.io/Shearlets.jl"),
    pages = [
        "Home" => "index.md",
        "How-to guides" => [
            "Common tasks" => "howto.md",
            "Inspect responses and choose parameters" => "howto_parameters.md",
            "Examples" => "examples.md",
        ],
        "Explanation" => "theory.md",
        "Reference" => "api.md",
    ],
    checkdocs = :exports,
)

deploydocs(; repo = "github.com/hakkelt/Shearlets.jl", devbranch = "master")
