package com.yunbo.rescue;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.LinearGradient;
import android.graphics.Shader;
import android.view.View;

/** Matches ThermalView's actual per-frame color mapping. A legend, not decoration. */
public final class TemperatureScaleView extends View {
    private final Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);
    public TemperatureScaleView(Context context){super(context);setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_NO);}
    @Override protected void onSizeChanged(int w,int h,int oldW,int oldH){
        int[] colors=new int[7];for(int i=0;i<colors.length;i++)colors[i]=ThermalView.color(i/6f);
        paint.setShader(new LinearGradient(0,0,w,0,colors,null,Shader.TileMode.CLAMP));
    }
    @Override protected void onDraw(Canvas canvas){super.onDraw(canvas);canvas.drawRoundRect(0,0,getWidth(),getHeight(),getHeight()/2f,getHeight()/2f,paint);}
}
