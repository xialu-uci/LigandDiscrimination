# Install once:  ] add ZipFile EzXML JLD2
using ZipFile, EzXML, JLD2, LigandDiscriminationLearning

# ── kD table (NYE prefix dropped): peptide => (mean, SD) in μM ──────────────
const KD = Dict(
    "9V" => 1.2,
    "6V" => 3.5,
    "3Y" => 10.4,
    "6T" => 27.6,
    "4D" => 41.8,
    "4A" => 62.3,
    "5Y" => 157.7,
)

# ── Minimal .ods reader: returns Dict((row, col) => value) for one sheet ────
const NS = ["table"  => "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
            "office" => "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
            "text"   => "urn:oasis:names:tc:opendocument:xmlns:text:1.0"]

function read_ods_sheet(path::AbstractString, sheet::AbstractString)
    zf = ZipFile.Reader(path)
    xml = ""
    for f in zf.files
        f.name == "content.xml" && (xml = read(f, String))
    end
    close(zf)

    doc   = parsexml(xml)
    table = findfirst("//table:table[@table:name='$sheet']", doc.root, NS)
    table === nothing && error("Sheet \"$sheet\" not found in $path")

    grid = Dict{Tuple{Int,Int},Any}()
    r = 0
    for row in findall("descendant::table:table-row", table, NS)
        rrep = haskey(row, "table:number-rows-repeated") ?
               parse(Int, row["table:number-rows-repeated"]) : 1
        cells = Tuple{Int,Any}[]            # (column, value) for this row
        c = 0
        for cell in findall("table:table-cell", row, NS)
            crep = haskey(cell, "table:number-columns-repeated") ?
                   parse(Int, cell["table:number-columns-repeated"]) : 1
            vtype = haskey(cell, "office:value-type") ? cell["office:value-type"] : ""
            val = nothing
            if vtype in ("float", "percentage", "currency")
                val = parse(Float64, cell["office:value"])
            elseif vtype == "string"
                val = strip(join(nodecontent.(findall("text:p", cell, NS)), "\n"))
            end
            if val !== nothing
                for k in 1:crep
                    push!(cells, (c + k, val))
                end
            end
            c += crep
        end
        # only expand repeated rows if they contain data (avoids huge empty repeats)
        for k in 1:(isempty(cells) ? 1 : rrep)
            for (cc, v) in cells
                grid[(r + k, cc)] = v
            end
        end
        r += rrep
    end
    return grid
end

# ── Pull one labelled section: returns (doses, header, data matrix) ─────────
# Layout: label in column 1, header row directly below, then data rows until
# column 1 is empty.
function read_section(grid, label::AbstractString)
    nrows = maximum(first, keys(grid))
    ncols = maximum(last, keys(grid))

    label_row = findfirst(r -> get(grid, (r, 1), nothing) == label, 1:nrows)
    label_row === nothing && error("Section \"$label\" not found")
    hdr_row = label_row + 1

    # header: column => name (only non-empty header cells after column 1)
    header = Dict(c => String(grid[(hdr_row, c)])
                  for c in 2:ncols if haskey(grid, (hdr_row, c)))

    doses = Float64[]
    r = hdr_row + 1
    while haskey(grid, (r, 1)) && grid[(r, 1)] isa Real
        push!(doses, grid[(r, 1)])
        r += 1
    end
    first_data = hdr_row + 1

    resp(c) = [Float64(grid[(first_data + i - 1, c)]) for i in eachindex(doses)]
    println(doses)
    return doses, header, resp
end

# ── Build the [x kD response] matrix (one row per dose × peptide) ───────────
function build_matrix(doses, header, resp; suffix = "")
    rows = Vector{Vector{Float64}}()
    for c in sort(collect(keys(header)))
        name = header[c]
        # when suffix = " KO", keep only KO columns and strip the suffix
        if suffix != ""
            endswith(name, suffix) || continue
            name = String(strip(replace(name, suffix => "")))
        elseif endswith(name, " KO")
            continue
        end
        if !haskey(KD, name)
            @warn "No kD for peptide \"$name\" – skipping"
            continue
        end
        y = 1e-2 * resp(c)
        for (x, yi) in zip(doses, y)
            push!(rows, [x, KD[name], yi])
        end
    end
    # println(rows)
    return permutedims(reduce(hcat, rows))     # N×3 Matrix{Float64}
end

datadir = joinpath(LigandDiscriminationLearning.asset_dir, "data")
# ── File 1: cytotoxic & helper ──────────────────────────────────────────────
g1 = read_ods_sheet(joinpath(datadir, "source-data-cyto-helper-rd.ods"), "Panel B")

cyto   = build_matrix(read_section(g1, "Cytotoxic")...)
helper = build_matrix(read_section(g1, "Helper")...)

# ── File 2: CD8 KO ──────────────────────────────────────────────────────────
g2 = read_ods_sheet(joinpath(datadir,"source-data-rd-KO.ods"), "Panel A")

cd8ko = build_matrix(read_section(g2, "CD8 KO")...)

# ── Save ────────────────────────────────────────────────────────────────────
jldsave(joinpath(datadir, "cytotoxic-dose-response.jld2");     data = cyto)
jldsave(joinpath(datadir,"helper-dose-response.jld2");        data = helper)
jldsave(joinpath(datadir,"cytotoxic-cd8ko-dose-response.jld2"); data = cd8ko)

@info "Saved" size(cyto) size(helper) size(cd8ko)   