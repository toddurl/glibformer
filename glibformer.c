#include "glibformer.h"

#include <math.h>
#include <string.h>

/* Convenience macro for row-major matrices */
#define MAT(buf, row, col, stride) ((buf)[(row) * (stride) + (col)])

/* --- GBytes-backed matrix boxed type ------------------------------------- */

G_DEFINE_BOXED_TYPE (GlibformerMatrix,
                     glibformer_matrix,
                     glibformer_matrix_copy,
                     glibformer_matrix_free)

/* Create a matrix by copying floats into a new GBytes blob */
GlibformerMatrix *
glibformer_matrix_new_from_floats (const gfloat *src,
                                   guint         rows,
                                   guint         cols)
{
    g_return_val_if_fail (src != NULL, NULL);

    gsize n = (gsize) rows * (gsize) cols;
    gfloat *buf = g_new (gfloat, n);

    memcpy (buf, src, sizeof (gfloat) * n);

    GBytes *blob = g_bytes_new_take (buf, sizeof (gfloat) * n);

    GlibformerMatrix *m = g_new0 (GlibformerMatrix, 1);
    m->rows = rows;
    m->cols = cols;
    m->blob = blob;
    m->data = (const gfloat *) g_bytes_get_data (blob, NULL);

    return m;
}

/* Wrap an existing GBytes blob as a matrix (no copy, refcounted) */
GlibformerMatrix *
glibformer_matrix_new_from_bytes (GBytes *blob,
                                  guint   rows,
                                  guint   cols)
{
    g_return_val_if_fail (blob != NULL, NULL);

    gsize n_bytes = 0;
    const gfloat *data = g_bytes_get_data (blob, &n_bytes);
    gsize expected = (gsize) rows * (gsize) cols * sizeof (gfloat);

    g_return_val_if_fail (n_bytes == expected, NULL);

    GlibformerMatrix *m = g_new0 (GlibformerMatrix, 1);
    m->rows = rows;
    m->cols = cols;
    m->blob = g_bytes_ref (blob);
    m->data = data;

    return m;
}

/* Boxed-type copy: duplicate the underlying blob */
GlibformerMatrix *
glibformer_matrix_copy (const GlibformerMatrix *m)
{
    if (!m)
        return NULL;

    return glibformer_matrix_new_from_bytes (m->blob, m->rows, m->cols);
}

/* Boxed-type free: unref blob, free wrapper */
void
glibformer_matrix_free (GlibformerMatrix *m)
{
    if (!m)
        return;

    if (m->blob)
        g_bytes_unref (m->blob);

    g_free (m);
}

/* --- GlibformerModel definition ------------------------------------------ */

struct _GlibformerModel {
    GObject parent_instance;

    guint vocab_size;
    guint d_model;
    guint max_seq_len;

    /* Stored model weights as GBytes-backed matrices */
    GlibformerMatrix *tok_embedding; /* [vocab_size x d_model] */
    GlibformerMatrix *pos_embedding; /* [max_seq_len x d_model] */
    GlibformerMatrix *w_q;           /* [d_model x d_model] */
    GlibformerMatrix *w_k;           /* [d_model x d_model] */
    GlibformerMatrix *w_v;           /* [d_model x d_model] */
    GlibformerMatrix *w_o;           /* [d_model x d_model] */

    /* Scratch buffers for forward pass */
    gfloat *x;    /* [max_seq_len x d_model] */
    gfloat *q;    /* [max_seq_len x d_model] */
    gfloat *k;    /* [max_seq_len x d_model] */
    gfloat *v;    /* [max_seq_len x d_model] */
    gfloat *att;  /* [max_seq_len x max_seq_len] */
    gfloat *ctx;  /* [max_seq_len x d_model] */
    gfloat *last; /* [d_model] */
};

G_DEFINE_TYPE (GlibformerModel, glibformer_model, G_TYPE_OBJECT)

/* --- Utility functions ---------------------------------------------------- */

static gfloat
dot_f32 (const gfloat *a,
         const gfloat *b,
         guint         n)
{
    gfloat s = 0.0f;

    for (guint i = 0; i < n; ++i)
        s += a[i] * b[i];

    return s;
}

static void
softmax_inplace (gfloat *x,
                 guint   n)
{
    gfloat maxv = x[0];

    for (guint i = 1; i < n; ++i)
        if (x[i] > maxv)
            maxv = x[i];

    gfloat sum = 0.0f;

    for (guint i = 0; i < n; ++i) {
        x[i] = expf (x[i] - maxv);
        sum += x[i];
    }

    if (sum > 0.0f) {
        for (guint i = 0; i < n; ++i)
            x[i] /= sum;
    }
}

/* Matrix-vector multiply using GlibformerMatrix weights */
static void
matmul_vec (const gfloat       *x,
            const GlibformerMatrix *W,
            gfloat             *out)
{
    g_return_if_fail (W != NULL);
    g_return_if_fail (W->data != NULL);

    guint rows = W->rows;
    guint cols = W->cols;
    const gfloat *w = W->data;

    for (guint i = 0; i < rows; ++i) {
        gfloat s = 0.0f;
        for (guint j = 0; j < cols; ++j)
            s += w[i * cols + j] * x[j];
        out[i] = s;
    }
}

/* --- GObject boilerplate -------------------------------------------------- */

static void
glibformer_model_dispose (GObject *object)
{
    GlibformerModel *self = GLIBFORMER_MODEL (object);

    /* Free weight matrices */
    glibformer_matrix_free (self->tok_embedding);
    glibformer_matrix_free (self->pos_embedding);
    glibformer_matrix_free (self->w_q);
    glibformer_matrix_free (self->w_k);
    glibformer_matrix_free (self->w_v);
    glibformer_matrix_free (self->w_o);

    /* Free scratch buffers */
    g_clear_pointer (&self->x,   g_free);
    g_clear_pointer (&self->q,   g_free);
    g_clear_pointer (&self->k,   g_free);
    g_clear_pointer (&self->v,   g_free);
    g_clear_pointer (&self->att, g_free);
    g_clear_pointer (&self->ctx, g_free);
    g_clear_pointer (&self->last,g_free);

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
    /* Nothing here; all initialization happens in glibformer_model_new() and
     * glibformer_model_init_demo().
     */
}

/* --- Public API ----------------------------------------------------------- */

GlibformerModel *
glibformer_model_new (guint vocab_size,
                      guint d_model,
                      guint max_seq_len)
{
    GlibformerModel *self = g_object_new (GLIBFORMER_TYPE_MODEL, NULL);

    self->vocab_size = vocab_size;
    self->d_model    = d_model;
    self->max_seq_len= max_seq_len;

    /* Allocate scratch buffers */
    self->x    = g_new0 (gfloat, max_seq_len * d_model);
    self->q    = g_new0 (gfloat, max_seq_len * d_model);
    self->k    = g_new0 (gfloat, max_seq_len * d_model);
    self->v    = g_new0 (gfloat, max_seq_len * d_model);
    self->att  = g_new0 (gfloat, max_seq_len * max_seq_len);
    self->ctx  = g_new0 (gfloat, max_seq_len * d_model);
    self->last = g_new0 (gfloat, d_model);

    return self;
}

/* Helper function called from glibformer_model_init_demo */
static inline gfloat
next_f(guint *rng)
{
    *rng = (*rng) * 1664525u + 1013904223u;
    return (((*rng) >> 8) & 0xFFFFFFu) / (gfloat) 0xFFFFFFu - 0.5f;
}

/* Demo initializer: fills tiny random-ish weights and wraps them in matrices.
 * In a real system, this would be replaced by GGUF/GGML importers that
 * construct GlibformerMatrix from file-backed GBytes blobs.
 */
void
glibformer_model_init_demo (GlibformerModel *self,
                            guint            seed)
{
    g_return_if_fail (GLIBFORMER_IS_MODEL (self));

    guint V = self->vocab_size;
    guint D = self->d_model;
    guint T = self->max_seq_len;

    /* Allocate raw float buffers */
    gfloat *tok_buf = g_new (gfloat, V * D);
    gfloat *pos_buf = g_new (gfloat, T * D);
    gfloat *wq_buf  = g_new (gfloat, D * D);
    gfloat *wk_buf  = g_new (gfloat, D * D);
    gfloat *wv_buf  = g_new (gfloat, D * D);
    gfloat *wo_buf  = g_new (gfloat, D * D);

    /* Simple LCG for deterministic demo weights */
    guint rng = seed ? seed : 1;

    for (guint i = 0; i < V * D; ++i)
        tok_buf[i] = next_f(&rng);
    for (guint i = 0; i < T * D; ++i)
        pos_buf[i] = next_f(&rng);
    for (guint i = 0; i < D * D; ++i)
        wq_buf[i] = next_f(&rng);
    for (guint i = 0; i < D * D; ++i)
        wk_buf[i] = next_f(&rng);
    for (guint i = 0; i < D * D; ++i)
        wv_buf[i] = next_f(&rng);
    for (guint i = 0; i < D * D; ++i)
        wo_buf[i] = next_f(&rng);

    self->tok_embedding = glibformer_matrix_new_from_floats (tok_buf, V, D);
    self->pos_embedding = glibformer_matrix_new_from_floats (pos_buf, T, D);
    self->w_q           = glibformer_matrix_new_from_floats (wq_buf, D, D);
    self->w_k           = glibformer_matrix_new_from_floats (wk_buf, D, D);
    self->w_v           = glibformer_matrix_new_from_floats (wv_buf, D, D);
    self->w_o           = glibformer_matrix_new_from_floats (wo_buf, D, D);

    g_free (tok_buf);
    g_free (pos_buf);
    g_free (wq_buf);
    g_free (wk_buf);
    g_free (wv_buf);
    g_free (wo_buf);
}

/* Forward pass: single-head causal self-attention with GBytes-backed weights. */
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

    const gfloat *tok_data = self->tok_embedding->data;
    const gfloat *pos_data = self->pos_embedding->data;

    /* 1) Lookup token embeddings + positional embeddings */
    for (guint t = 0; t < T; ++t) {
        guint tok = tokens[t];
        g_return_if_fail (tok < self->vocab_size);

        for (guint d = 0; d < D; ++d) {
            gfloat tokv = MAT (tok_data, tok, d, D);
            gfloat posv = MAT (pos_data, t,   d, D);
            MAT (self->x, t, d, D) = tokv + posv;
        }
    }

    /* 2) Project x -> Q, K, V */
    for (guint t = 0; t < T; ++t) {
        matmul_vec (&self->x[t * D], self->w_q, &self->q[t * D]);
        matmul_vec (&self->x[t * D], self->w_k, &self->k[t * D]);
        matmul_vec (&self->x[t * D], self->w_v, &self->v[t * D]);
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

    /* 4) Take last token's context as hidden state */
    memcpy (self->last, &self->ctx[(T - 1) * D], sizeof (gfloat) * D);

    /* 5) Project hidden state to logits via Wo */
    matmul_vec (self->last, self->w_o, out_logits);
}

/* Simple dump of last hidden state for debugging */
void
glibformer_model_dump_last (GlibformerModel *self,
                            gfloat           *out_state_out)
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