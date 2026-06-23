#ifndef GLIBFORMER_H
#define GLIBFORMER_H

#include <glib-object.h>

G_BEGIN_DECLS

#define GLIBFORMER_TYPE_MODEL (glibformer_model_get_type())
G_DECLARE_FINAL_TYPE (GlibformerModel, glibformer_model, GLIBFORMER, MODEL, GObject)

GlibformerModel *glibformer_model_new          (guint vocab_size,
                                                guint d_model,
                                                guint max_seq_len);
void             glibformer_model_init_demo    (GlibformerModel *self,
                                                guint seed);
void             glibformer_model_forward      (GlibformerModel *self,
                                                const guint    *tokens,
                                                guint           n_tokens,
                                                gfloat         *out_logits);
void             glibformer_model_dump_last    (GlibformerModel *self,
                                                gfloat         *out_state_out);

guint            glibformer_model_vocab_size   (GlibformerModel *self);
guint            glibformer_model_d_model      (GlibformerModel *self);
guint            glibformer_model_max_seq_len  (GlibformerModel *self);

G_END_DECLS

#endif /* GLIBFORMER_H */
