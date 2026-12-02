package com.yunbo.rescue;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.view.View;

/** Displays native 32×24 samples. No interpolation, detection box, or invented object location. */
public final class ThermalView extends View {
    private final Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);
    private float[] frame;
    private boolean stale;
    public ThermalView(Context context) { super(context); setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_YES); }
    public void frame(float[] data, boolean stale) {
        if(this.frame==data&&this.stale==stale)return;
        this.frame=data; this.stale=stale;
        setContentDescription(data==null ? "热成像暂无有效温度矩阵" : stale ? "热成像历史帧，数据已过期" : "32 乘 24 热成像温度矩阵");
        invalidate();
    }
    private static final int[] COLORS={0xff181b39,0xff3e2871,0xff803c7a,0xffbf5668,0xffeb864d,0xffffc36d,0xfffff0b2};
    public static int color(float t) {
        float p=Math.max(0,Math.min(1,t))*(COLORS.length-1);
        int i=Math.min(COLORS.length-2,(int)p); float f=p-i;
        int a=COLORS[i], b=COLORS[i+1];
        return Color.rgb((int)(Color.red(a)+(Color.red(b)-Color.red(a))*f),
            (int)(Color.green(a)+(Color.green(b)-Color.green(a))*f),
            (int)(Color.blue(a)+(Color.blue(b)-Color.blue(a))*f));
    }
    @Override protected void onDraw(Canvas c) {
        super.onDraw(c); c.drawColor(frame==null?0xff1E2A31:0xff0B1423);
        if(frame==null){
            paint.setColor(0xff2C3A42);paint.setStrokeWidth(getResources().getDisplayMetrics().density);
            float step=32*getResources().getDisplayMetrics().density;
            for(float x=0;x<getWidth();x+=step)c.drawLine(x,0,x,getHeight(),paint);
            for(float y=0;y<getHeight();y+=step)c.drawLine(0,y,getWidth(),y,paint);
        }
        if(frame!=null) {
            float low=Float.MAX_VALUE,high=-Float.MAX_VALUE;
            for(float v:frame){low=Math.min(low,v);high=Math.max(high,v);}
            float range=Math.max(1,high-low), cell=Math.min(getWidth()/32f,getHeight()/24f);
            float x0=(getWidth()-cell*32)/2f,y0=(getHeight()-cell*24)/2f;
            for(int y=0;y<24;y++)for(int x=0;x<32;x++) {
                paint.setColor(color((frame[y*32+x]-low)/range));
                c.drawRect(x0+x*cell,y0+y*cell,x0+(x+1)*cell+.5f,y0+(y+1)*cell+.5f,paint);
            }
            if(stale){paint.setColor(0xb2182630);c.drawRect(0,0,getWidth(),getHeight(),paint);}
        }
        if(frame==null || stale) {
            paint.setColor(frame==null?0xff93A6AE:0xffD8E5EE);paint.setTextAlign(Paint.Align.CENTER);
            paint.setTextSize(14*getResources().getDisplayMetrics().scaledDensity);
            c.drawText(frame==null ? "等待热成像数据" : "历史帧 · 已过期",getWidth()/2f,getHeight()/2f,paint);
        }
    }
}
