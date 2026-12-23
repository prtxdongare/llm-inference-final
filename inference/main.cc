#include "include/json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace std;

const int DIM = 768;
const int LAYERS = 12;
const int HEADS = 12;
const int HEAD = DIM / HEADS;
const int VOCAB = 50257;
const int CONTEXT = 1024;
const int END_OF_TEXT = 50256;

using Row = vector<float>;
using Matrix = vector<Row>;

Matrix loadMatrix(string name, int rows, int cols) {
    ifstream file("../weights/transformer." + name + ".txt");
    Matrix m(rows, Row(cols));
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            if (!(file >> m[i][j])) {
                cerr << "problem reading " << name << endl;
                exit(1);
            }
        }
    }
    return m;
}

Row loadRow(string name, int size) {
    return loadMatrix(name, 1, size)[0];
}

struct Block {
    Row norm1W, norm1B;
    Matrix qkvW;    Row qkvB;
    Matrix outW;    Row outB;
    Row norm2W, norm2B;
    Matrix expandW; Row expandB;
    Matrix shrinkW; Row shrinkB;
};

Matrix tokenTable;
Matrix positionTable;
Block blocks[LAYERS];
Row finalW, finalB;

void loadModel() {
    tokenTable = loadMatrix("wte.weight", VOCAB, DIM);
    positionTable = loadMatrix("wpe.weight", CONTEXT, DIM);

    for (int i = 0; i < LAYERS; i++) {
        cerr << "loading layer " << i << endl;
        string p = "h." + to_string(i) + ".";
        Block &b = blocks[i];

        b.norm1W = loadRow(p + "ln_1.weight", DIM);
        b.norm1B = loadRow(p + "ln_1.bias", DIM);
        b.qkvW = loadMatrix(p + "attn.c_attn.weight", DIM, 3 * DIM);
        b.qkvB = loadRow(p + "attn.c_attn.bias", 3 * DIM);
        b.outW = loadMatrix(p + "attn.c_proj.weight", DIM, DIM);
        b.outB = loadRow(p + "attn.c_proj.bias", DIM);
        b.norm2W = loadRow(p + "ln_2.weight", DIM);
        b.norm2B = loadRow(p + "ln_2.bias", DIM);
        b.expandW = loadMatrix(p + "mlp.c_fc.weight", DIM, 4 * DIM);
        b.expandB = loadRow(p + "mlp.c_fc.bias", 4 * DIM);
        b.shrinkW = loadMatrix(p + "mlp.c_proj.weight", 4 * DIM, DIM);
        b.shrinkB = loadRow(p + "mlp.c_proj.bias", DIM);
    }

    finalW = loadRow("ln_f.weight", DIM);
    finalB = loadRow("ln_f.bias", DIM);
}

Row linear(const Row &input, const Matrix &w, const Row &bias) {
    Row output = bias;
    for (int i = 0; i < input.size(); i++)
        for (int j = 0; j < output.size(); j++)
            output[j] += input[i] * w[i][j];
    return output;
}

Row normalize(Row x, const Row &w, const Row &b) {
    float mean = 0;
    for (int i = 0; i < DIM; i++) mean += x[i];
    mean /= DIM;

    float variance = 0;
    for (int i = 0; i < DIM; i++) variance += (x[i] - mean) * (x[i] - mean);
    variance /= DIM;

    float spread = sqrt(variance + 0.00001f);
    for (int i = 0; i < DIM; i++)
        x[i] = (x[i] - mean) / spread * w[i] + b[i];
    return x;
}

void softmax(Row &s) {
    float biggest = s[0];
    for (int i = 1; i < s.size(); i++) biggest = max(biggest, s[i]);

    float total = 0;
    for (int i = 0; i < s.size(); i++) {
        s[i] = exp(s[i] - biggest);
        total += s[i];
    }
    for (int i = 0; i < s.size(); i++) s[i] /= total;
}

float gelu(float x) {
    float c = sqrt(2.0f / 3.14159265f);
    return 0.5f * x * (1 + tanh(c * (x + 0.044715f * x * x * x)));
}

void addTo(Row &a, const Row &b) {
    for (int i = 0; i < a.size(); i++) a[i] += b[i];
}

Matrix attention(const Matrix &x, const Block &b) {
    int n = x.size();

    // The projection packs queries, keys, and values in that order.
    Matrix qkv(n);
    for (int t = 0; t < n; t++) qkv[t] = linear(x[t], b.qkvW, b.qkvB);

    Matrix mixed(n, Row(DIM, 0));
    for (int h = 0; h < HEADS; h++) {
        int start = h * HEAD;

        for (int i = 0; i < n; i++) {
            // Only positions up to i are visible to this token.
            Row score(i + 1);
            for (int j = 0; j <= i; j++) {
                float dot = 0;
                for (int d = 0; d < HEAD; d++)
                    dot += qkv[i][start + d] * qkv[j][DIM + start + d];
                score[j] = dot / sqrt((float)HEAD);
            }
            softmax(score);

            for (int j = 0; j <= i; j++)
                for (int d = 0; d < HEAD; d++)
                    mixed[i][start + d] += score[j] * qkv[j][2 * DIM + start + d];
        }
    }

    for (int t = 0; t < n; t++) mixed[t] = linear(mixed[t], b.outW, b.outB);
    return mixed;
}

Row mlp(const Row &x, const Block &b) {
    Row expanded = linear(x, b.expandW, b.expandB);
    for (float &value : expanded) value = gelu(value);
    return linear(expanded, b.shrinkW, b.shrinkB);
}

Row predict(const vector<int> &ids) {
    int n = ids.size();

    Matrix x(n);
    for (int t = 0; t < n; t++) {
        x[t] = tokenTable[ids[t]];
        addTo(x[t], positionTable[t]);
    }

    for (int l = 0; l < LAYERS; l++) {
        const Block &b = blocks[l];

        Matrix normalized(n);
        for (int t = 0; t < n; t++)
            normalized[t] = normalize(x[t], b.norm1W, b.norm1B);
        Matrix attended = attention(normalized, b);
        for (int t = 0; t < n; t++) addTo(x[t], attended[t]);

        for (int t = 0; t < n; t++)
            addTo(x[t], mlp(normalize(x[t], b.norm2W, b.norm2B), b));
    }

    // GPT-2 reuses the token embeddings to score the next token.
    Row last = normalize(x[n - 1], finalW, finalB);
    Row scores(VOCAB, 0);
    for (int v = 0; v < VOCAB; v++)
        for (int d = 0; d < DIM; d++)
            scores[v] += last[d] * tokenTable[v][d];
    return scores;
}

int pickToken(const Row &scores) {
    const int K = 40;
    const float TEMPERATURE = 0.8f;

    vector<pair<float, int>> order; // (score, id)
    for (int i = 0; i < VOCAB; i++) order.push_back({scores[i], i});
    sort(order.rbegin(), order.rend());

    Row chance(K);
    for (int i = 0; i < K; i++) chance[i] = order[i].first / TEMPERATURE;
    softmax(chance);

    float r = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    float running = 0;
    for (int i = 0; i < K; i++) {
        running += chance[i];
        if (r <= running) return order[i].second;
    }
    return order[K - 1].second;
}

int main() {
    using json = nlohmann::json;
    loadModel();
    srand(time(0));
    cout << json{{"ready", true}}.dump() << endl;

    string line;
    while (getline(cin, line)) {
        json request = json::parse(line);
        vector<int> ids = request["ids"].get<vector<int>>();
        int maxNewTokens = request["tokens"].get<int>();

        bool valid = !ids.empty();
        for (int i = 0; i < ids.size(); i++)
            if (ids[i] < 0 || ids[i] >= VOCAB) valid = false;
        if (!valid) {
            cout << json{{"error", "Invalid GPT-2 token IDs."}}.dump() << endl;
            continue;
        }

        for (int k = 0; k < maxNewTokens && ids.size() < CONTEXT; k++) {
            int next = pickToken(predict(ids));
            ids.push_back(next);
            cout << json{{"id", next}}.dump() << endl;
            if (next == END_OF_TEXT) break;
        }
        cout << json{{"done", true}}.dump() << endl;
    }
}
