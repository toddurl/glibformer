#include "glibformer.h"
#include <math.h>
#include <string.h>

struct _GlibformerModel {
    GObject parent_instance;

    guint vocab_size;
    guint d_model;
    guint max_seq_len;

    /* Minimal weights: embedding + position + single-head self-attention + LM head.
     * Shapes:
     *   tok_embedding : [vocab_size, d_model]
     *   pos_embedding : [max_seq_len, d_model]
     *   w_q / w_k / w_v / w_o : [d_model, d_model]
     *   lm_head       : [vocab_size, d_model]  (logits = last_state dot lm_head[row])
     */
    gfloat *tok_embedding;
    gfloat *pos_embedding;
    gfloat *w_q;
    gfloat *w_k;
    gfloat *w_v;
    gfloat *w_o;
    gfloat *lm_head;

    /* Scratch buffers kept on the object so you can inspect them in a debugger. */
    gfloat *x;       /* [max_seq_len, d_model] input embeddings + positions */
    gfloat *q;       /* [max_seq_len, d_model] */
    gfloat *k;       /* [max_seq_len, d_model] */
    gfloat *v;       /* [max_seq_len, d_model] */
    gfloat *att;     /* [max_seq_len, max_seq_len] causal attention weights */
    gfloat *ctx;     /* [max_seq_len, d_model] context vectors after attention */
    gfloat *last;    /* [d_model] cached final token state */
};

G_DEFINE_FINAL_TYPE (GlibformerModel, glibformer_model, G_TYPE_OBJECT)

#define MAT(m, row, col, stride) ((m)[(row) * (stride) + (col)])
#define EPS 1e-6f

static void
free_and_null (gfloat **p)
{
    g_clear_pointer ((gpointer *) p, g_free);
}

static void
alloc_or_die (gfloat **p, gsize count)
{
    *p = g_new0 (gfloat, count);
    g_assert (*p != NULL);
}

static inline gfloat
rand_sym (GRand *r, gfloat scale)
{
    return ((gfloat) g_rand_double_range (r, -1.0, 1.0)) * scale;
}

static void
matmul_vec (const gfloat *in,
            const gfloat *w,
            gfloat       *out,
            guint         rows,
            guint         cols)
{
    /* out[j] = sum_i in[i] * w[i, j] ; w is [rows, cols] */
    for (guint j = 0; j < cols; ++j) {
        gfloat s = 0.0f;
        for (guint i = 0; i < rows; ++i)
            s += in[i] * MAT (w, i, j, cols);
        out[j] = s;
    }
}

static gfloat
dot_f32 (const gfloat *a, const gfloat *b, guint n)
{
    gfloat s = 0.0f;
    for (guint i = 0; i < n; ++i)
        s += a[i] * b[i];
    return s;
}

static void
softmax_inplace (gfloat *x, guint n)
{
    gfloat maxv = -G_MAXFLOAT;
    gfloat sum = 0.0f;

    for (guint i = 0; i < n; ++i)
        if (x[i] > maxv)
            maxv = x[i];

    for (guint i = 0; i < n; ++i) {
        x[i] = expf (x[i] - maxv);
        sum += x[i];
    }

    sum = MAX (sum, EPS);
    for (guint i = 0; i < n; ++i)
        x[i] /= sum;
}

static void
glibformer_model_dispose (GObject *object)
{
    GlibformerModel *self = GLIBFORMER_MODEL (object);

    free_and_null (&self->tok_embedding);
    free_and_null (&self->pos_embedding);
    free_and_null (&self->w_q);
    free_and_null (&self->w_k);
    free_and_null (&self->w_v);
    free_and_null (&self->w_o);
    free_and_null (&self->lm_head);
    free_and_null (&self->x);
    free_and_null (&self->q);
    free_and_null (&self->k);
    free_and_null (&self->v);
    free_and_null (&self->att);
    free_and_null (&self->ctx);
    free_and_null (&self->last);

    G_OBJECT_CLASS (glibformer_model_parent_class)->dispose (object);
}

static void
glibformer_model_class_init (GlibformerModelClass *klass)
{
    GObjectClass *object_class = G_OBJECT_CLASS (klass);
    object_class->dispose = glibformer_model_dispose;
}

static void
glibformer_model_init (GlibformerModel *self)
{
}

GlibformerModel *
glibformer_model_new (guint vocab_size,
                      guint d_model,
                      guint max_seq_len)
{
    GlibformerModel *self;

    g_return_val_if_fail (vocab_size > 1, NULL);
    g_return_val_if_fail (d_model > 1, NULL);
    g_return_val_if_fail (max_seq_len > 0, NULL);

    self = g_object_new (GLIBFORMER_TYPE_MODEL, NULL);
    self->vocab_size = vocab_size;
    self->d_model = d_model;
    self->max_seq_len = max_seq_len;

    alloc_or_die (&self->tok_embedding, (gsize) vocab_size * d_model);
    alloc_or_die (&self->pos_embedding, (gsize) max_seq_len * d_model);
    alloc_or_die (&self->w_q,           (gsize) d_model * d_model);
    alloc_or_die (&self->w_k,           (gsize) d_model * d_model);
    alloc_or_die (&self->w_v,           (gsize) d_model * d_model);
    alloc_or_die (&self->w_o,           (gsize) d_model * d_model);
    alloc_or_die (&self->lm_head,       (gsize) vocab_size * d_model);

    alloc_or_die (&self->x,             (gsize) max_seq_len * d_model);
    alloc_or_die (&self->q,             (gsize) max_seq_len * d_model);
    alloc_or_die (&self->k,             (gsize) max_seq_len * d_model);
    alloc_or_die (&self->v,             (gsize) max_seq_len * d_model);
    alloc_or_die (&self->att,           (gsize) max_seq_len * max_seq_len);
    alloc_or_die (&self->ctx,           (gsize) max_seq_len * d_model);
    alloc_or_die (&self->last,          d_model);

    return self;
}

void
glibformer_model_init_demo (GlibformerModel *self,
                            guint            seed)
{
    GRand *r;
    gfloat scale;

    g_return_if_fail (GLIBFORMER_IS_MODEL (self));

    r = g_rand_new_with_seed (seed);
    scale = 0.10f;

    for (guint i = 0; i < self->vocab_size * self->d_model; ++i)
        self->tok_embedding[i] = rand_sym (r, scale);

    for (guint i = 0; i < self->max_seq_len * self->d_model; ++i)
        self->pos_embedding[i] = rand_sym (r, scale);

    for (guint i = 0; i < self->d_model * self->d_model; ++i) {
        self->w_q[i] = rand_sym (r, scale);
        self->w_k[i] = rand_sym (r, scale);
        self->w_v[i] = rand_sym (r, scale);
        self->w_o[i] = rand_sym (r, scale);
    }

    for (guint i = 0; i < self->vocab_size * self->d_model; ++i)
        self->lm_head[i] = rand_sym (r, scale);

    g_rand_free (r);
}

void
glibformer_model_forward (GlibformerModel *self,
                          const guint      *tokens,
                          guint             n_tokens,
                          gfloat           *out_logits)
{
    guint T;
    guint D;
    gfloat inv_sqrt_d;

    g_return_if_fail (GLIBFORMER_IS_MODEL (self));
    g_return_if_fail (tokens != NULL);
    g_return_if_fail (out_logits != NULL);
    g_return_if_fail (n_tokens > 0 && n_tokens <= self->max_seq_len);

    T = n_tokens;
    D = self->d_model;
    inv_sqrt_d = 1.0f / sqrtf ((gfloat) D);

    memset (self->x,   0, sizeof (gfloat) * self->max_seq_len * D);
    memset (self->q,   0, sizeof (gfloat) * self->max_seq_len * D);
    memset (self->k,   0, sizeof (gfloat) * self->max_seq_len * D);
    memset (self->v,   0, sizeof (gfloat) * self->max_seq_len * D);
    memset (self->att, 0, sizeof (gfloat) * self->max_seq_len * self->max_seq_len);
    memset (self->ctx, 0, sizeof (gfloat) * self->max_seq_len * D);
    memset (self->last,0, sizeof (gfloat) * D);

    /* 1) Lookup token embeddings + positional embeddings */
    for (guint t = 0; t < T; ++t) {
        guint tok = tokens[t];
        g_return_if_fail (tok < self->vocab_size);

        for (guint d = 0; d < D; ++d) {
            gfloat tokv = MAT (self->tok_embedding, tok, d, D);
            gfloat posv = MAT (self->pos_embedding, t, d, D);
            MAT (self->x, t, d, D) = tokv + posv;
        }
    }

    /* 2) Project x -> Q, K, V */
    for (guint t = 0; t < T; ++t) {
        matmul_vec (&self->x[t * D], self->w_q, &self->q[t * D], D, D);
        matmul_vec (&self->x[t * D], self->w_k, &self->k[t * D], D, D);
        matmul_vec (&self->x[t * D], self->w_v, &self->v[t * D], D, D);
    }

    /* 3) Causal self-attention: each position attends only to <= current position */
    for (guint t = 0; t < T; ++t) {
        for (guint j = 0; j < T; ++j) {
            if (j > t) {
                MAT (self->att, t, j, self->max_seq_len) = -1e30f;
            } else {
                gfloat score = dot_f32 (&self->q[t * D], &self->k[j * D], D) * inv_sqrt_d;
                MAT (self->att, t, j, self->max_seq_len) = score;
            }
        }

        softmax_inplace (&self->att[t * self->max_seq_len], T);

        for (guint d = 0; d < D; ++d) {
            gfloat s = 0.0f;
            for (guint j = 0; j < T; ++j)
                s += MAT (self->att, t, j, self->max_seq_len) * MAT (self->v, j, d, D);
            MAT (self->ctx, t, d, D) = s;
        }
    }

    /* 4) Output projection + residual */
    {
        g_autofree gfloat *tmp = g_new0 (gfloat, D);
        for (guint t = 0; t < T; ++t) {
            matmul_vec (&self->ctx[t * D], self->w_o, tmp, D, D);
            for (guint d = 0; d < D; ++d)
                MAT (self->ctx, t, d, D) = MAT (self->x, t, d, D) + tmp[d];
        }
    }

    /* 5) Cache final token state */
    memcpy (self->last, &self->ctx[(T - 1) * D], sizeof (gfloat) * D);

    /* 6) LM head: logits[v] = dot(last_state, lm_head[v]) */
    for (guint v = 0; v < self->vocab_size; ++v)
        out_logits[v] = dot_f32 (self->last, &self->lm_head[v * D], D);
}

void
glibformer_model_dump_last (GlibformerModel *self,
                             gfloat          *out_state_out)
{
    g_return_if_fail (GLIBFORMER_IS_MODEL (self));
    g_return_if_fail (out_state_out != NULL);
    memcpy (out_state_out, self->last, sizeof (gfloat) * self->d_model);
}

guint
glibformer_model_vocab_size (GlibformerModel *self)
{
    g_return_val_if_fail (GLIBFORMER_IS_MODEL (self), 0);
    return self->vocab_size;
}

guint
glibformer_model_d_model (GlibformerModel *self)
{
    g_return_val_if_fail (GLIBFORMER_IS_MODEL (self), 0);
    return self->d_model;
}

guint
glibformer_model_max_seq_len (GlibformerModel *self)
{
    g_return_val_if_fail (GLIBFORMER_IS_MODEL (self), 0);
    return self->max_seq_len;
}
