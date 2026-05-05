using Pkg; Pkg.add(["Flux", "SQLite", "JSON", "GeoInterface", "GeometryOps"])
using Flux, SQLite, JSON, GeoInterface, GeometryOps

db = SQLite.DB("../kantoku-collector/data/kantoku.db")

Point = Tuple{Float32, Float32}
Stroke = Vector{Point}

struct Sample
    label::String
    strokes::Vector{GeoInterface.Polygon}
end

polyline(stroke::Stroke) = GeoInterface.Polygon([stroke])
polyline(strokes::Vector{Stroke}) = map(polyline, strokes)

max_strokes = 0
samples = Vector{Sample}()
rows = DBInterface.execute(db, "SELECT label, strokes FROM samples WHERE label IN ('あ', 'い', 'う', 'え', 'お')")

for row = rows
    label = row[:label]
    vector = JSON.parse(row[:strokes], Vector{Stroke})
    global max_strokes = max(max_strokes, length(vector))
    strokes = polyline(vector)

    push!(samples, Sample(label, strokes))
end

SIMPLIFY_SIZE = 15
n_inputnodes = 2 * SIMPLIFY_SIZE * max_strokes

labels = ["あ", "い", "う", "え", "お"]
xs = Vector{Matrix{Float32}}()
ys = Vector{String}()
for sample = samples
    strokes = map(
        (stroke) -> GeoInterface.coordinates(simplify(stroke, number=SIMPLIFY_SIZE))[1],
        sample.strokes
    )

    array = zeros(max_strokes, SIMPLIFY_SIZE * 2)

    for (i, points) = Iterators.enumerate(strokes)
        for (j, point) = Iterators.enumerate(points)
            array[i, 2j - 1] = point[1]
            array[i, 2j] = y = point[2]
        end
    end

    push!(xs, array)
    push!(ys, sample.label)
end

n_samples = length(samples)
n_test_samples = 15
n_train_samples = n_samples - n_test_samples

x_train = xs[1:n_train_samples - 1]
x_test = xs[n_train_samples:n_samples]

y_train = ys[1:n_train_samples - 1]
y_test = ys[n_train_samples:n_samples]

model = Chain(
    (x) -> reshape(x, (n_inputnodes, 1)),
    Dense(n_inputnodes => 45, sigmoid),
    Dense(45 => 5, sigmoid),
)

data = Flux.DataLoader(
    (x_train, y_train),
    shuffle=true,
)

optimizer = Flux.setup(Adam(), model)

function accuracy()
    correct = 0
    for (x, y) = Iterators.zip(x_test, y_test)
        probs = model(x)
        prediction = labels[argmax(probs)[1]]

        if prediction == y
            correct += 1
        end
    end

    return correct / n_test_samples
end

function loss(model, x, y)
    return Flux.crossentropy(model(x[1]), Flux.onehotbatch(y, labels))
end

for epoch in 1:50
    Flux.train!(loss, model, data, optimizer)
    println(accuracy())
end
