# Run from the figures directory. No models are refitted.
library(ggplot2)
library(patchwork)
base <- "."
readfile <- function(f) read.csv(file.path(base,f),check.names=FALSE)
obs <- read.csv("fig3_observed.csv")
curves <- readfile("fig3_curves.csv")
cp <- readfile("fig3_changepoints.csv")
fit <- readfile("../output/table_fit_statistics.csv")

models <- c("Model 2","Model 3","Tang model","Model 4")
cols <- setNames(c("#4269d0","#6cc5b0","#d4a017","#ff725c"),models)
curves$model <- factor(curves$model,levels=models)
cp$model <- factor(cp$model,levels=models)
cp <- cp[order(cp$model),]
shapes <- c(16,17,15,18,1,2,0,5,6,3,4,8,7,10,12,13)
studies <- unique(fit$manuscript)
titles <- c("(A) Rafii et al. (2015)","(B) Packer et al. (2017)","(C) Mao et al. (2020)","(D) Wu et al. (2024)")
panel <- function(i){
 s <- studies[i]
 d <- subset(obs,manuscript==s)
 f <- subset(fit,manuscript==s)
 z <- subset(cp,manuscript==s)
 a <- subset(curves,manuscript==s)
 stopifnot(identical(f$model,models),all(f$n==nrow(d)))
 for(j in 1:4){
  b <- subset(a,model==models[j])
  # Linear interpolation at four off-grid intakes in Rafii
  y <- approx(b$protein,b$fit,d$protein,rule=2)$y
  e <- sum((d$outcome-y)^2)
  v <- c(1-e/sum((d$outcome-mean(d$outcome))^2),sqrt(e/nrow(d)))
  stopifnot(all(round(v,3)==round(c(f$R2[j],f$RMSPE[j]),3)))
 }
 g <- ggplot(d,aes(protein,outcome))+
  geom_point(aes(shape=factor(id,levels=1:16)),size=1.45,colour="grey40",alpha=.8)+
  geom_line(data=a,aes(protein,fit,colour=model),linewidth=.7)+
  geom_vline(data=z,aes(xintercept=cp,colour=model),linetype="dashed",linewidth=.45)+
  scale_colour_manual(values=cols)+scale_shape_manual(values=shapes,drop=FALSE)+
  scale_x_continuous(breaks=seq(0,2.5,.5),limits=c(0,2.6))+
  expand_limits(y=0)+labs(title=titles[i],x="Protein intake (g/kg/day)",y=expression({}^{13}*CO[2]))+
  theme_bw(base_size=10,base_family="Arial")+
  theme(panel.grid.minor=element_blank(),legend.position="none",plot.title=element_text(face="bold",size=11))
 f$y <- 4:1
 stopifnot(identical(as.character(z$model),f$model))
 f$cp <- z$cp
 tab <- ggplot(f)+
  annotate("rect",xmin=0,xmax=1,ymin=4.55,ymax=6.6,fill="#EFF3F6")+
  annotate("text",x=c(.103,.45,.45,.79),y=c(5.07,6.05,5.07,6.05),
           label=c("Model","Change-point","(g/kg/day)","In-sample fit"),
           hjust=c(0,.5,.5,.5),family="Arial",fontface=c(2,2,1,2),size=2.95)+
  annotate("text",x=c(.68,.9),y=5.07,label=c("R²","RMSPE"),family="Arial",size=2.95)+
  annotate("segment",x=.6,xend=.6,y=0.5,yend=6.6,colour="#C5CDD2",linewidth=.28)+
  geom_segment(aes(x=.012,xend=.082,y=y,yend=y,colour=model),linewidth=1.1)+
  geom_text(aes(x=.103,y=y,label=model),hjust=0,family="Arial",size=2.95)+
  geom_text(aes(x=.45,y=y,label=sprintf("%.2f",cp)),family="Arial",size=3.05)+
  geom_text(aes(x=.68,y=y,label=sprintf("%.3f",R2)),family="Arial",size=2.95)+
  geom_text(aes(x=.90,y=y,label=sprintf("%.3f",RMSPE)),family="Arial",size=2.95)+
  scale_colour_manual(values=cols)+coord_cartesian(xlim=c(0,1),ylim=c(0,6.6),expand=FALSE)+
  theme_void()+theme(legend.position="none",plot.margin=margin(0,6,4,0))
 (g/tab)+plot_layout(heights=c(2.05,1))
}
p <- wrap_plots(lapply(1:4,panel),ncol=2)
out <- "."
ggsave(file.path(out,"Fig3_actual_data.tiff"),p,width=7.4,height=8.4,dpi=600,device=ragg::agg_tiff,compression="lzw")
ggsave(file.path(out,"Fig3_actual_data.pdf"),p,width=7.4,height=8.4,device=cairo_pdf)

fig <- p
